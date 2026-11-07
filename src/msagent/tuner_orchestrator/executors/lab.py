"""analysis.run 执行器：CPU 分析沙箱（agent 提供脚本，机器执行并留痕）。

契约（与 ``tasks/lab_tools.py`` 的触发层共用一份参数校验）：

* **写入边界**：脚本文件只落 ``run_dir/analysis-lab/<task_id>/``，cwd 焊死在该
  目录。沙箱可**只读**整个 run 目录（含全部采集交付件——这是分析的原材料）。
* **无卡**：子进程 env 清空 ``ASCEND_RT_VISIBLE_DEVICES``（torch_npu 初始化即
  响亮失败——CPU 分析沙箱里这是设计不是故障）＋ ``PYTHONDONTWRITEBYTECODE=1``
  （防脚本 import run 树内模块时 ``.pyc`` 落到源码旁污染读侧面）。
* **帽子**：件数/单件/总量在触发层校验；执行超时缺省 300s、上限 900s；
  stdout/stderr 留档各 100KB、回传预览各 4KB。
* **脚本失败是内容不是事故**：非零退出与超时都算**服务成功**（沙箱跑完了，
  退出码与输出在 metrics 里供 agent 迭代），不进失败计数、不重试——agent 修
  脚本改内容重提即新任务（幂等键含全部输入）。

**净树与产物守护（毕即查）**：沙箱是纪律面＋审计面，不是 OS 级 jail（同用户
同文件系统）——一个违约脚本物理上能写到沙箱外。故每次实验后立即核对两处：

1. **已登记产物**：全部经 ArtifactStore.verify 重算 sha——脚本改写采集件会在
   后续对账才暴露，届时无人知道是哪次实验干的；毕即查把延迟爆发变成当场
   归因（error_class=lab_artifact_dirty）。
2. **已知工程树**：``round-*/tuning/*/plan.json`` 登记的 work_dir 逐棵
   ``git status --porcelain`` 前后比对——脏树会在 op.baseline/edit 的净树门
   才 block，归因模糊；毕即查把 block 提前到本任务（lab_tree_dirty）。

round-1 首归因时可能还没有任何 plan.json（无已知树）——此时守护记
``no_known_trees``，信任边界由契约与审计（脚本 sha256 全录）兜，如实留痕。
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from msagent.tuner_orchestrator.executors import patch as pt
from msagent.tuner_orchestrator.executors.base import ExecutorDeps, failed, succeeded
from msagent.tuner_orchestrator.state.artifacts import sha256_of
from msagent.tuner_orchestrator.tasks.lab_tools import validate_lab_inputs
from msagent.tuner_orchestrator.tasks.model import RunnerContext

__all__ = ["register", "run_lab"]

# lab_result.json 里 stdout/stderr 的留档上限（字符）；回传 metrics 的预览另用
# 4KB。留档是审计面（脚本自己 print 的诊断原样可回放），预览是迭代面（agent
# 当场看尾段修脚本）——两个量级不同故分开
_LAB_OUTPUT_CAP_CHARS = 100_000
_LAB_PREVIEW_CHARS = 4_000
# 输出清单（沙箱里新生成的文件）最多记多少件——再多说明该分次跑
_LAB_MAX_OUTPUT_FILES = 64
# analysis-lab/ 保留最近多少个实验目录（构造时清老，防长 run 膨胀）
_LAB_RETAIN_DIRS = 50

_RESULT_NAME = "lab_result.json"


def run_lab(context: RunnerContext, deps: ExecutorDeps) -> Any:
    """执行一次分析实验。入：``RunnerContext``（task.params 带 files/entry/
    timeout_sec）。出：TaskResult 形的 dict。

    脚本非零退出/超时＝服务成功（内容归 agent 迭代）；守护违约（产物/工程树
    被写）＝任务失败（error_class 钉死归因）。
    """
    task = context.task
    run_dir = Path(context.run_dir)
    params, timeout_sec, refusal = validate_lab_inputs(
        (task.params or {}).get("files"),
        (task.params or {}).get("entry"),
        (task.params or {}).get("timeout_sec"),
    )
    if refusal:
        # 触发层已按同一份校验教过；到这里还有脏输入＝直调或存储漂移
        return failed(f"沙箱输入不合规：{refusal}", "contract_violation")

    lab_root = run_dir / "analysis-lab"
    _prune_labs(lab_root)
    lab_dir = lab_root / task.task_id
    lab_dir.mkdir(parents=True, exist_ok=True)
    for name, content in params["files"].items():
        target = lab_dir / Path(*_posix_segments(name))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    trees = _known_trees(run_dir, deps, lab_root)
    before_status = {str(t): _tree_status(deps, t) for t in trees}

    env = dict(os.environ)
    # 无卡焊死：ASCEND_RT_VISIBLE_DEVICES 清空使 torch_npu 初始化失败——沙箱
    # 是 CPU 分析环境，测量与 NPU 实验不在本通道的职权内
    env["ASCEND_RT_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    started = time.monotonic()
    exit_code: int | None = None
    timed_out = False
    stdout_text = ""
    stderr_text = ""
    try:
        proc = subprocess.run(
            [sys.executable, params["entry"]],
            cwd=str(lab_dir),
            env=env,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout_sec,
        )
        exit_code = proc.returncode
        stdout_text = proc.stdout or ""
        stderr_text = proc.stderr or ""
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        stdout_text = _as_text(exc.stdout)
        stderr_text = _as_text(exc.stderr)
    duration_sec = round(time.monotonic() - started, 2)

    # 守护：已登记产物重算 sha；已知工程树 porcelain 前后比对
    artifact_hits = _artifact_violations(context.extra.get("artifacts"))
    tree_hits = [
        str(t)
        for t in trees
        if before_status[str(t)] is not None
        and _tree_status(deps, t) != before_status[str(t)]
    ]
    tree_guard = _guard_status(trees, tree_hits)

    outputs = _list_outputs(lab_dir, set(params["files"]))
    result_rel = f"analysis-lab/{task.task_id}/{_RESULT_NAME}"
    stdout_tail = _tail(stdout_text, _LAB_PREVIEW_CHARS)
    stderr_tail = _tail(stderr_text, _LAB_PREVIEW_CHARS)
    _write_result(
        lab_dir / _RESULT_NAME,
        {
            "task_id": task.task_id,
            "entry": params["entry"],
            "argv": [sys.executable, params["entry"]],
            "files": [
                {
                    "name": name,
                    "sha256": hashlib.sha256(
                        content.encode("utf-8")
                    ).hexdigest(),
                    "size_bytes": len(content.encode("utf-8")),
                }
                for name, content in sorted(params["files"].items())
            ],
            "timeout_sec": timeout_sec,
            "exit_code": exit_code,
            "timed_out": timed_out,
            "duration_sec": duration_sec,
            "stdout": _tail(stdout_text, _LAB_OUTPUT_CAP_CHARS),
            "stderr": _tail(stderr_text, _LAB_OUTPUT_CAP_CHARS),
            "stdout_tail": stdout_tail,
            "stderr_tail": stderr_tail,
            "outputs": outputs,
            "tree_guard": tree_guard,
            "artifact_guard": "clean" if not artifact_hits else "dirty",
            "created_at": datetime.now(timezone.utc).isoformat(),
        },
    )

    metrics = {
        "exit_code": exit_code,
        "timed_out": timed_out,
        "duration_sec": duration_sec,
        "stdout_tail": stdout_tail,
        "stderr_tail": stderr_tail,
        "lab_result": result_rel,
        "output_files": len(outputs),
        "tree_guard": tree_guard,
    }
    if artifact_hits:
        return failed(
            "沙箱实验改写了已登记产物（毕即查守护）："
            + "；".join(artifact_hits[:5])
            + "——采集件是控制面口径的数据源，不得改写；要算副本，把数据读进沙箱再算",
            "lab_artifact_dirty",
            exit_code=exit_code if exit_code is not None else 1,
            metrics=metrics,
        )
    if tree_hits:
        return failed(
            "沙箱实验弄脏了工程树（毕即查守护）："
            + "；".join(tree_hits[:5])
            + "——脚本只能写沙箱目录；脏树会 block 后续净树门，先把越轨写入清掉再重提",
            "lab_tree_dirty",
            exit_code=exit_code if exit_code is not None else 1,
            metrics=metrics,
        )
    return succeeded(metrics=metrics)


def register(registry: Any, deps: ExecutorDeps) -> None:
    """入：``registry`` 执行器注册表、``deps`` 共用依赖。出：无（登记本模块的动作）。"""
    registry.register("analysis.run", lambda ctx: run_lab(ctx, deps))


# ---------------------------------------------------------------- 内部


def _posix_segments(name: str) -> tuple[str, ...]:
    """入：已过校验的相对文件名。出：路径段元组（写盘用，跨平台安全）。"""
    return tuple(part for part in name.split("/") if part)


def _as_text(data: Any) -> str:
    """入：TimeoutExpired 捕获到的输出（str/bytes/None）。出：安全字符串。"""
    if data is None:
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    return str(data)


def _tail(text: str, cap: int) -> str:
    """入：文本、上限。出：末段（尾部是报错与汇总行所在——诊断价值最高的部分）。"""
    if len(text) <= cap:
        return text
    return "…（前段截断）…" + text[-cap:]


def _write_result(path: Path, payload: dict[str, Any]) -> None:
    """落 lab_result.json。失败不抛（实验结果已在手，留档失败不该吞掉它）。"""
    try:
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
        )
    except OSError:
        pass


def _prune_labs(lab_root: Path) -> None:
    """保留最近 ``_LAB_RETAIN_DIRS`` 个实验目录，清更老的（尽力而为）。"""
    if not lab_root.is_dir():
        return
    try:
        dirs = [p for p in lab_root.iterdir() if p.is_dir()]
    except OSError:
        return
    dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for stale in dirs[_LAB_RETAIN_DIRS:]:
        try:
            shutil.rmtree(stale)
        except OSError:
            pass


def _known_trees(run_dir: Path, deps: ExecutorDeps, lab_root: Path) -> list[Path]:
    """出：已知工程树＝配置解析的 resolved 树＋plan.json 登记的 work_dir，去重锚定。

    resolved 树（``vllm_ascend_root`` / ``vllm_root``，经 ``editable_trees``——
    与 op.baseline 净树门同一条树口径）PREFLIGHT 起就在场：analyst 沙箱跑在
    ATTRIBUTION、那时还没有任何 plan.json，只看 plan.json 会让守护在它最该
    值班的时段空转。排除包含沙箱根的树（work_dir 极少指向 run 目录本身，
    但指向了会把 analysis-lab 的新目录当成脏树——误报）。
    """
    trees: list[Path] = []
    seen: set[str] = set()

    def _consider(claimed: str) -> None:
        anchored = pt._anchor_work_dir(deps, claimed)  # noqa: SLF001 - 归一纪律单点
        if anchored is None or not anchored.is_dir():
            return
        try:
            if lab_root.is_relative_to(anchored):
                return
        except (OSError, ValueError):
            return
        key = str(anchored)
        if key not in seen:
            seen.add(key)
            trees.append(anchored)

    for resolved in pt.editable_trees(deps):
        _consider(resolved)
    for plan in sorted(run_dir.glob("round-*/tuning/*/plan.json")):
        try:
            data = json.loads(plan.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        claimed = str((data or {}).get("work_dir") or "").strip()
        if claimed:
            _consider(claimed)
    return trees


def _tree_status(deps: ExecutorDeps, tree: Path) -> str | None:
    """出：该树的 porcelain 全文；取不到（非 git 仓/git 不可用）为 None。"""
    ok, out, _ = pt._git(  # noqa: SLF001 - 与 patch 执行器同一条 git 通道
        deps, tree, ["status", "--porcelain", "--untracked-files=all"]
    )
    return out if ok else None


def _guard_status(trees: list[Path], hits: list[str]) -> str:
    """出：守护状态一句话（留档与 metrics 共用）。"""
    if hits:
        return "dirty"
    if not trees:
        return "no_known_trees"
    return "clean"


def _artifact_violations(artifacts: Any) -> list[str]:
    """出：被改写/缺失的已登记产物清单（全部重算 sha 比对登记值）。"""
    if artifacts is None:
        return []
    store = getattr(artifacts, "_store", None)  # noqa: SLF001 - 枚举登记面未暴露
    if store is None:
        return []
    hits: list[str] = []
    try:
        rows = store.all_artifacts()
    except Exception:  # noqa: BLE001 - 守护不得反噬实验本身
        return []
    for row in rows:
        rel = str(row.get("path") or "")
        if not rel:
            continue
        try:
            ok, message = artifacts.verify(rel)
        except Exception:  # noqa: BLE001 - 单件失败不清算全部
            continue
        if not ok:
            hits.append(message or rel)
    return hits


def _list_outputs(lab_dir: Path, inputs: set[str]) -> list[dict[str, Any]]:
    """出：沙箱里新生成的文件清单（名字/大小/sha256，封顶 64 件）。"""
    outputs: list[dict[str, Any]] = []
    for path in sorted(lab_dir.rglob("*")):
        if len(outputs) >= _LAB_MAX_OUTPUT_FILES:
            break
        if not path.is_file():
            continue
        rel = path.relative_to(lab_dir).as_posix()
        if rel in inputs or rel == _RESULT_NAME:
            continue
        try:
            size = path.stat().st_size
            digest = sha256_of(path) if size <= 8 * 1024 * 1024 else ""
        except OSError:
            continue
        outputs.append({"name": rel, "size_bytes": size, "sha256": digest})
    return outputs
