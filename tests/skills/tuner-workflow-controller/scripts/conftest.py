"""P0 判定库测试的共用 fixture 与工具。

产物目录树由代码生成（不手摆文件）——schema 变更只需改此处一处。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest
import tuner
from domain_agents.common.skills.factory import SkillFactory

# 冻结的旧实现与本测试同目录（差分基准，永不修改）。
LEGACY_SCRIPT = Path(__file__).parent / "legacy_eval.py"
# CLI 壳子的位置由生产代码的 skill 解析器给出（源码树优先，装包后回退到打包副本）——
# 测试不自己拼仓库路径，目录层级调整时跟着生产代码走。
SHELL_SCRIPT = (
    SkillFactory.get_default_skills_dir()
    / "tuner"
    / "tuner-workflow-controller"
    / "scripts"
    / "tuner_workflow_eval.py"
)


def make_round(
    round_no: int,
    *,
    gain_last: float = 3.0,
    gain_baseline: float | None = None,
    throughput: float = 103.0,
    precision_pass: bool = True,
    service_stable: bool = True,
    status: str = "active",
    action: str | None = "keep",
    candidates_remaining: Any = 3,
    comparable: bool | None = None,
    effective_commit: str | None = None,
    **extra: Any,
) -> dict:
    """构造一份合法的 round-N.json 内容。"""
    e2e: dict[str, Any] = {
        "throughput_median": throughput,
        "gain_vs_baseline_pct": gain_baseline
        if gain_baseline is not None
        else gain_last,
        "gain_vs_last_effective_pct": gain_last,
        "precision_pass": precision_pass,
        "service_stable": service_stable,
    }
    if comparable is not None:
        e2e["comparable"] = comparable

    data: dict[str, Any] = {
        "round": round_no,
        "selected_op": f"op_{round_no}",
        "e2e": e2e,
        "action": action,
        "status": status,
        "candidates_remaining": candidates_remaining,
    }
    if effective_commit is not None:
        data["effective_commit"] = effective_commit
    data.update(extra)
    return data


def make_baseline(
    *,
    throughput: float = 100.0,
    base_commit: str = "c0",
    user_goal: dict | None = None,
    **extra: Any,
) -> dict:
    """构造一份合法的 baseline.json 内容。"""
    data: dict[str, Any] = {
        "model": "demo-model",
        "base_commit": base_commit,
        "throughput_median": throughput,
        "bench_lock": {
            "seed": 0,
            "temperature": 0,
            "num_prompts": 64,
            "input_len": 128,
            "output_len": 128,
            "max_concurrency": 16,
        },
        "golden_baseline_consistency": 0.97,
        "user_goal": user_goal if user_goal is not None else {},
    }
    data.update(extra)
    return data


@pytest.fixture
def make_run(tmp_path: Path):
    """构造 ``tuner-<model>-<ts>/`` 产物目录树。

    ``rounds`` 为 ``{轮号: round 内容 | None}``；值为 ``None`` 表示该轮目录存在
    但 JSON 损坏（写入非法内容）。
    """

    def _make(
        rounds: dict[int, dict | None] | None = None,
        *,
        baseline: dict | None | str = "default",
        name: str = "tuner-demo-20260101T000000",
    ) -> Path:
        root = tmp_path / name
        (root / "baseline").mkdir(parents=True)

        if baseline == "default":
            baseline = make_baseline()
        if baseline is not None:
            (root / "baseline" / "baseline.json").write_text(
                json.dumps(baseline, ensure_ascii=False, indent=2), encoding="utf-8"
            )

        for round_no, payload in (rounds or {}).items():
            round_dir = root / f"round-{round_no}"
            round_dir.mkdir()
            target = round_dir / f"round-{round_no}.json"
            if payload is None:
                target.write_text("{ broken json ...", encoding="utf-8")
            else:
                target.write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
                )
        return root

    return _make


def _subprocess_env() -> dict[str, str]:
    """子进程环境：``PYTHONPATH`` 只含 ``msagent`` 所在目录，**不继承父进程的值**。

    需要补一条：pytest 经 ``pythonpath = [".", "src"]`` 把 ``src`` 放进本进程的
    ``sys.path``，但该设置不传播到子进程。路径从**已导入的 msagent 模块**反推
    （源码树下是 ``src``，装包后是 ``site-packages``），不假设仓库布局。

    为何不继承（也不透传 ``sys.path``）：IDE（PyCharm 等）经 ``PYTHONPATH`` 注入
    pydev/helpers，其中的 ``sitecustomize`` 会在子进程里接管 stdout，使
    ``capture_output`` 拿不到壳子的 JSON（表现为 ``proc.stdout`` 为空/None）。
    壳子只需要 msagent 可导入，别无依赖，故这里给一条干净的最小值。
    """
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(tuner.__file__).resolve().parent.parent)
    # 同理屏蔽 IDE 的其余注入点：这些都会让子进程加载 IDE 的 stdout 包装。
    for noisy in ("PYCHARM_HOSTED", "PYDEVD_LOAD_VALUES_ASYNC", "PYTEST_CURRENT_TEST"):
        env.pop(noisy, None)
    return env


def run_script(
    script: Path, root: Path, *args: str, cwd: Path | None = None
) -> tuple[int, dict]:
    """以子进程执行脚本，返回 ``(退出码, verdict JSON)``。

    **结果经 ``--output`` 落盘读取，不走 stdout 管道**：IDE（PyCharm 等）会给子进程
    注入接管 stdout 的钩子，使 ``capture_output`` 拿到空字符串——此时若依赖管道，
    差分测试会退化成"空对空"比较而假通过。落盘路径不受这类包装影响。

    调用方自己传了 ``--output`` 时沿用其路径读取（不再额外注入一个），
    这样无论谁指定落盘位置，返回的都是真正的 verdict。
    """
    explicit = _explicit_output_path(args)
    with tempfile.TemporaryDirectory() as tmp:
        argv = [sys.executable, str(script), "--root", str(root), *args]
        verdict_path = explicit
        if verdict_path is None:
            verdict_path = Path(tmp) / "verdict.json"
            argv += ["--output", str(verdict_path)]
        proc = subprocess.run(
            argv,
            check=False,
            capture_output=True,
            text=True,
            cwd=str(cwd) if cwd else None,
            env=_subprocess_env(),
            timeout=120,
        )
        payload = _read_verdict(proc, verdict_path)
    return proc.returncode, payload


def _explicit_output_path(args: tuple[str, ...]) -> Path | None:
    """取调用方自己传入的 ``--output`` 路径（没传则 ``None``）。"""
    for flag, value in zip(args, args[1:]):
        if flag == "--output":
            return Path(value)
    return None


def _read_verdict(
    proc: subprocess.CompletedProcess[str], verdict_path: Path | None
) -> dict:
    """优先读落盘的 verdict，回退到 stdout；两者皆空则给出诊断 payload。"""
    if verdict_path is not None and verdict_path.is_file():
        text = verdict_path.read_text(encoding="utf-8").strip()
        if text:
            return dict(json.loads(text))

    stdout = (proc.stdout or "").strip()
    if stdout:
        try:
            return dict(json.loads(stdout))
        except json.JSONDecodeError:
            return {"_unparsed_stdout": stdout, "_stderr": proc.stderr}
    # 壳子在 import 失败等场景下不产出 verdict（由 CLI 契约测试断言 stderr）。
    return {"_stderr": proc.stderr or ""}


def run_legacy(root: Path, *args: str) -> tuple[int, dict]:
    """运行**冻结的旧实现**（差分基准，永不修改）。"""
    return run_script(LEGACY_SCRIPT, root, *args)


def run_shell(root: Path, *args: str, cwd: Path | None = None) -> tuple[int, dict]:
    """运行改写后的 CLI 壳子。"""
    return run_script(SHELL_SCRIPT, root, *args, cwd=cwd)
