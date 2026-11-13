"""analysis_run：归因会话内的分析实验沙箱（analyst 放宽刀，第五条触发通道）。

设计定位——把「分析计算」与「测量」分开（11-08 用户拍板「要放宽」）：

* **放开的**：analyst 写脚本＋CPU 跑分析——自由计算已采数据、敏感性验算、
  手搓解析 roofline（形状推 FLOPs/bytes × SoC 峰值）。此前这半边焊死
  （analyst 无 shell 无文件写），归因只能读不能算。
* **不放开的**：测量（起负载/采 profiling/跑基准）与 NPU 执行。度量主权
  （口径不可被提议方改动）不因此开口子——沙箱无卡（env 清空
  ``ASCEND_RT_VISIBLE_DEVICES``，torch_npu 初始化即失败），测量动作仍只在
  控制面。与 operator 的 forbidden 句「测量经 run_test 触发、禁 shell 自跑」
  同一条线的另一侧。

与 bound/caller 同族（thin-trigger）：agent 调、机器执行、经同一条
``Dispatcher.submit/execute`` 复用门禁与幂等、``origin="coordinator"``、
事件留痕、不抛异常、预算随实例。**与防自证纪律的关系**：bound 初筛的读数
不回传（那是控制面判读的口径数据）；沙箱输出**直接回传预览**——它是 agent
自己写的脚本算自己的推演，不是控制面测量，自证风险不适用。全量输出仍落
``lab_result.json``（含每个脚本文件的 sha256，审计可回放）。

主权标记纪律（教育面，本刀不做机器强校验——候真机首验漂移信号再上）：
沙箱产物是**辅助证据**（定向假设、敏感性验算、解析 roofline）；入池排名的
``score_pct`` 仍须引自控制面采集件；沙箱结论与排行冲突时写 key_findings 或
ESCALATE，不得静默改序。
"""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from msagent.tuner_orchestrator.policy import actions as ac
from msagent.tuner_orchestrator.tasks.model import (
    Task,
    make_idempotency_key,
    make_task_id,
)

if TYPE_CHECKING:
    from msagent.tuner_orchestrator.executors.base import ExecutorDeps
    from msagent.tuner_orchestrator.state.store import StateStore
    from msagent.tuner_orchestrator.tasks.dispatcher import Dispatcher

__all__ = [
    "LAB_MAX_FILES",
    "LAB_MAX_FILE_BYTES",
    "LAB_MAX_TOTAL_BYTES",
    "LAB_RUN_BUDGET",
    "LAB_TIMEOUT_DEFAULT_SEC",
    "LAB_TIMEOUT_MAX_SEC",
    "LabTools",
    "validate_lab_inputs",
]

# 会话内实验次数上限的缺省。每次实验是 agent 的一次分析迭代（写脚本→看输出→
# 修脚本），上限防的是失控循环烧 wall-clock（单次最长 900s CPU），不是防诚实
# 迭代——20 的量级＝一个 roofline 验算（2-3 次）＋两三个敏感性实验富余
LAB_RUN_BUDGET = 20

# 输入面的帽子（触发层与执行器共用一份校验——两套标准必漂移）：
# 件数、单件大小、总大小。分析脚本是文本，2MB 总帽对几十行脚本＋数据切片
# 绰绰有余；超帽说明该去 get_artifact 切片读数而不是把数据塞进脚本
LAB_MAX_FILES = 32
LAB_MAX_FILE_BYTES = 256 * 1024
LAB_MAX_TOTAL_BYTES = 2 * 1024 * 1024

# 执行超时：缺省与上限。CPU 分析脚本 300s 够跑完绝大多数 csv 聚合；真需要
# 更长（如全量 kernel_details 逐行统计）显式给到 900 封顶——再长说明该分次跑
LAB_TIMEOUT_DEFAULT_SEC = 300
LAB_TIMEOUT_MAX_SEC = 900


def validate_lab_inputs(
    files: Any, entry: Any, timeout_sec: Any
) -> tuple[dict[str, Any], int, str]:
    """入：三个原始参数。出：``(有效参数, 超时秒, 拒绝理由)``——理由非空即拒。

    触发层与执行器共用这一份校验：触发层拒绝带教学（agent 当场能改），执行器
    拒绝挡直调与漂移（defensive）。两处各写一套必漂移，而漂移的那套会被当成
    权威。
    """
    if not isinstance(files, dict) or not files:
        return {}, 0, "files 须是非空 dict（文件名→内容）"
    if len(files) > LAB_MAX_FILES:
        return {}, 0, f"文件数 {len(files)} 超上限 {LAB_MAX_FILES}——拆小或分次跑"
    total = 0
    for name, content in files.items():
        if not isinstance(name, str) or not _safe_rel_name(name):
            return {}, 0, f"文件名不合法：{name!r}——须是相对路径、不含 .. 或绝对形态"
        if not isinstance(content, str):
            return {}, 0, f"文件 {name} 的内容须是字符串（utf-8 文本）"
        size = len(content.encode("utf-8"))
        if size > LAB_MAX_FILE_BYTES:
            return {}, 0, f"文件 {name} 有 {size} 字节，超单件上限 {LAB_MAX_FILE_BYTES}"
        total += size
    if total > LAB_MAX_TOTAL_BYTES:
        return {}, 0, f"输入总量 {total} 字节超上限 {LAB_MAX_TOTAL_BYTES}——数据用 get_artifact 切片读，不要塞进脚本"
    if not isinstance(entry, str) or entry not in files:
        return {}, 0, "entry 须是 files 里的一个文件名（入口脚本）"
    if timeout_sec is None:
        effective = LAB_TIMEOUT_DEFAULT_SEC
    elif isinstance(timeout_sec, bool) or not isinstance(timeout_sec, int):
        return {}, 0, "timeout_sec 须是整数秒（缺省 300、上限 900）"
    elif not 1 <= timeout_sec <= LAB_TIMEOUT_MAX_SEC:
        return {}, 0, f"timeout_sec 须在 1..{LAB_TIMEOUT_MAX_SEC} 之间（缺省 300）"
    else:
        effective = timeout_sec
    params: dict[str, Any] = {
        "files": {str(k): v for k, v in files.items()},
        "entry": entry,
        "timeout_sec": effective,
    }
    return params, effective, ""


def _safe_rel_name(name: str) -> bool:
    """入：文件名。出：是否是安全的相对路径名（沙箱内）。

    拒绝对对路径、``..`` 段、反斜杠与冒号（Windows 盘符形态/Windows 绝对形态）、
    空段。允许子目录（``data/x.csv``），但段内容必须干净——沙箱的写入边界靠
    这一条守住。
    """
    if not name or name != name.strip() or "\\" in name or ":" in name:
        return False
    path = PurePosixPath(name)
    if path.is_absolute() or not path.parts:
        return False
    return all(part not in ("", ".", "..") for part in path.parts)


class LabTools:
    """``analysis.run`` 的会话内触发器（analyst 分析实验沙箱）。

    构造后即可调用：``tools.run(files, entry, timeout_sec)``。每次 agent 调起
    一个新实例——预算随实例走（与 RunTestTrigger / BoundTools 同一条纪律）。
    不做 op 子状态门：analyst 承接的相位（F 蒸馏/G 派生）无子状态机，工具只在
    analyst 调起时构造，位置由构造绑定。
    """

    def __init__(
        self,
        *,
        deps: ExecutorDeps,
        store: StateStore,
        dispatcher: Dispatcher,
        run_dir: Path | str,
        phase: str,
        round_no: int,
        budget: int = LAB_RUN_BUDGET,
    ) -> None:
        self._deps = deps
        self._store = store
        self._dispatcher = dispatcher
        self._run_dir = Path(run_dir)
        self._phase = phase
        self._round_no = round_no
        self._budget = int(budget)
        self._used = 0

    def run(
        self,
        files: dict[str, str],
        entry: str,
        timeout_sec: int | None = None,
    ) -> dict[str, Any]:
        """在 CPU 沙箱里跑一段 agent 自写的分析脚本。

        入：``files`` 文件名→内容、``entry`` 入口文件名、``timeout_sec`` 超时秒
        （缺省 300、上限 900）。
        出：结果字典——族规九键（``ok`` / ``status`` / ``tool`` / ``task_id`` /
        ``artifacts`` / ``error`` / ``hint`` / ``used`` / ``budget``）＋沙箱五键
        （``exit_code`` / ``timed_out`` / ``duration_sec`` / ``stdout_tail`` /
        ``stderr_tail``，各 4KB 预览）。全量输出在 ``analysis-lab/<task_id>/
        lab_result.json``（``artifacts`` 带相对路径，get_artifact 可读）。
        不抛异常：契约不符、超预算、执行失败都如实返回 ``ok=False`` 与可操作
        指引——工具面抛异常会崩掉整个会话。
        """
        try:
            return self._trigger(files, entry, timeout_sec)
        except Exception as exc:  # noqa: BLE001 - 工具契约：不抛
            return self._self_error(exc)

    # ------------------------------------------------------------ 内部

    def _trigger(
        self,
        files: Any,
        entry: Any,
        timeout_sec: Any,
    ) -> dict[str, Any]:
        """主干：契约校验 → 预算门 → 构任务 → 派发执行 → 事件 → 返回。"""
        params, _effective, refusal = validate_lab_inputs(files, entry, timeout_sec)
        if refusal:
            return self._refusal(refusal, "改对参数后重提——帽子与命名规则见工具说明", reason="contract")

        if self._used >= self._budget:
            return self._refusal(
                f"本会话 analysis_run 已用 {self._used} 次（上限 {self._budget}）",
                "实验预算耗尽——已有实验的 lab_result.json 都还在（get_artifact "
                "可读），先把已有结论用起来；确需新实验须提升预算（显式配置）",
                reason="budget",
            )

        action = "analysis.run"
        meta = ac.action(action)
        task = Task(
            task_id=make_task_id(
                self._round_no,
                action,
                self._store.next_task_seq(self._round_no),
            ),
            kind=action,
            phase=self._phase,
            round_no=self._round_no,
            params=params,
            idempotency_key=make_idempotency_key(action, params),
            requires_resources=list(meta.requires_resources)
            if meta
            else [],
            side_effects=list(meta.side_effects) if meta else [],
            timeout_sec=0,
            origin="coordinator",
        )
        if not self._dispatcher.submit(task):
            # 同 id 重放被 append-only 拒收（11-08 件2）：不执行不烧预算，
            # 拒收痕在 task_submit_refused 事件里
            return self._refusal(
                f"分析任务 {task.task_id} 与已有任务行撞号，未执行——这是控制面"
                "内部异常，不是你的调用有问题",
                "原样重试一次；再撞就把 task_submit_refused 事件号报给人工",
                reason="duplicate_task_id",
            )
        # 审计键与 intent_* 分开（#55 同款纪律）：工具层被拒的调用也要有机器侧
        # 痕迹——「证据不在渲染面＝不存在」
        self._store.append_event(
            "analysis_run_triggered",
            {
                "tool": "analysis_run",
                "action": action,
                "task_id": task.task_id,
                "entry": params["entry"],
                "files": len(params["files"]),
                "used": self._used + 1,
                "budget": self._budget,
            },
            phase=self._phase,
            round_no=self._round_no,
        )
        result = self._dispatcher.execute(task)
        if result.status != "blocked":
            self._used += 1

        previews: dict[str, Any] = {}
        reused_from = ""
        if result.ok and result.metrics.get("reused_from"):
            reused_from = str(result.metrics["reused_from"])
            previews = _previews_from_lab_file(self._run_dir, reused_from)
            # 复用路径的产物位置由触发层重建（caller_scan 同款兜底）：复用
            # TaskResult 的 metrics 只有 reused_from，读数的入口不能因此消失
            rel_result = f"analysis-lab/{reused_from}/lab_result.json"
        else:
            if result.metrics:
                previews = {
                    key: result.metrics.get(key)
                    for key in (
                        "exit_code",
                        "timed_out",
                        "duration_sec",
                        "stdout_tail",
                        "stderr_tail",
                    )
                }
            rel_result = result.metrics.get("lab_result") if result.metrics else None

        if result.status == "blocked":
            hint = "资源被占——稍后重试本次调用（不计入次数上限）"
        elif reused_from:
            hint = (
                "同内容（files+entry+timeout）幂等复用——上次的结果如上，改一个字"
                "才是新实验。全量在 "
                f"analysis-lab/{reused_from}/lab_result.json"
            )
        elif result.ok and previews.get("timed_out"):
            hint = (
                "脚本超时被杀——加 timeout_sec（上限 "
                f"{LAB_TIMEOUT_MAX_SEC}）或把脚本改小分次跑；改了内容即新跑"
            )
        elif result.ok and previews.get("exit_code") not in (None, 0):
            hint = "脚本非零退出——看 stderr_tail 修脚本后重提（改内容即新跑，同内容重发只会复用同一结果）"
        elif result.ok:
            hint = (
                "实验跑完。产物是辅助证据：入池排名的 score_pct 仍须引自控制面"
                "采集件；结论与排行冲突时写 key_findings 或 ESCALATE，不得静默改序"
            )
        else:
            hint = "读 error 里的说明修正后重试——被拒的说明都带着修法"
        paths = [rel_result] if rel_result else []
        answer: dict[str, Any] = {
            "ok": result.ok,
            "status": result.status,
            "tool": "analysis_run",
            "task_id": task.task_id,
            "artifacts": paths,
            "error": result.error if not result.ok else None,
            "hint": hint,
            "used": self._used,
            "budget": self._budget,
        }
        answer.update(previews)
        return answer

    def _refusal(self, error: str, hint: str, *, reason: str = "") -> dict[str, Any]:
        """入：拒绝说明、指引、原因。出：未派发的拒绝结果（#55 纪律：拒绝也
        留机器侧痕迹）。"""
        self._store.append_event(
            "analysis_run_refused",
            {"reason": reason, "used": self._used, "budget": self._budget},
            phase=self._phase,
            round_no=self._round_no,
        )
        return {
            "ok": False,
            "status": "refused",
            "tool": "analysis_run",
            "task_id": "",
            "artifacts": [],
            "error": error,
            "hint": hint,
            "used": self._used,
            "budget": self._budget,
        }

    def _self_error(self, exc: Exception) -> dict[str, Any]:
        """触发通道自身故障的兜底返回（工具契约：不抛）。"""
        return {
            "ok": False,
            "status": "error",
            "tool": "analysis_run",
            "task_id": "",
            "artifacts": [],
            "error": f"触发通道自身故障（{type(exc).__name__}: {exc}）",
            "hint": "这不是实验失败——可重试一次；仍如此则检查 get_state 的事实",
            "used": self._used,
            "budget": self._budget,
        }


def _previews_from_lab_file(run_dir: Path, task_id: str) -> dict[str, Any]:
    """入：run 目录、被复用任务的 id。出：从盘上 lab_result.json 重建的五键预览。

    复用路径的 TaskResult.metrics 只有 ``reused_from``——读数的入口不能因为
    复用而消失（caller_scan 同款兜底）。结果件已被保留策略清理时返回空 dict，
    由 hint 说明改内容重跑。
    """
    try:
        data = json.loads(
            (run_dir / "analysis-lab" / task_id / "lab_result.json").read_text(
                encoding="utf-8"
            )
        )
    except (OSError, json.JSONDecodeError):
        return {}
    return {
        "exit_code": data.get("exit_code"),
        "timed_out": bool(data.get("timed_out")),
        "duration_sec": data.get("duration_sec"),
        "stdout_tail": data.get("stdout_tail"),
        "stderr_tail": data.get("stderr_tail"),
    }
