"""只读上下文工具：``get_state`` / ``get_artifact`` / ``why_denied``。

**拉取式，不靠对话记忆。** 长会话里数字必然漂移——真机上曾因凭记忆断言预授权状态而
走错分支，而产物是唯一事实。所以不把长参考塞进提示词常驻，改由 AI 按需拉取。

三个工具都是**只读**的：不写产物、不改控制态、不派任务。它们与 ``emit_intent`` 构成
AI 的全部接口——一条写路径，三条读路径。

``get_artifact`` 的路径沙箱与 PolicyGate 同源：只接受 run 目录内的相对路径。读取
通道若能逃出 run 目录，"AI 无副作用"这个性质就只剩写入一侧成立了。
"""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from msagent.tuner_orchestrator.agents.projection import project
from msagent.tuner_orchestrator.intents import model as im

if TYPE_CHECKING:
    from msagent.tuner_orchestrator.state.store import StateStore

__all__ = [
    "ContextReader",
    "MAX_ARTIFACT_BYTES",
    "get_artifact",
    "get_state",
    "why_denied",
]

# 单次读取产物的字节上限。采集交付件可达数百 MB，整份喂进上下文既装不下也无意义；
# 超限时给出大小与路径，由 AI 改用更有针对性的请求（或由分析脚本处理）。
MAX_ARTIFACT_BYTES = 256 * 1024


def get_state(
    run_dir: Path, *, phase: str, round_no: int, store: StateStore | None = None
) -> dict[str, Any]:
    """出：当前状态的投影摘要（供 ``REQUEST {kind: "state"}`` 答复）。

    入：``run_dir`` run 目录、``phase`` 当前阶段、``round_no`` 轮号、``store`` 控制态。

    与装配提示词用的是**同一个投影**：AI 拉取到的状态与它收到的提示词同源，否则
    两者会给出不一致的事实，而 AI 无从判断该信哪个。
    """
    proj = project(run_dir, phase=phase, round_no=round_no, store=store)
    return {
        "phase": proj.phase,
        "round_no": proj.round_no,
        "model": proj.model,
        "goal": proj.goal,
        "bench_lock": proj.bench_lock,
        "baseline_throughput": proj.baseline_throughput,
        "golden_consistency": proj.golden_consistency,
        "expected_product": proj.expected_product,
        "proposable": list(proj.proposable),
        "loads": [
            {
                "name": load.name,
                "has_operator_stats": load.has_operator_stats,
                "analysis_files": list(load.analysis_files),
                "missing": list(load.missing),
                # 刀③ 刀D：截断 rank 摘出归因输入——get_state 与提示词同一投影，
                # 会话中途拉状态也必须看得见这个面（否则两处事实不一致）
                "truncated_ranks": list(load.truncated_ranks),
            }
            for load in proj.loads
        ],
        "selected": proj.selected,
        "candidates_total": proj.candidates_total,
        "rounds": [
            {
                "round_no": item.round_no,
                "op": item.op,
                "gain_vs_baseline_pct": item.gain_vs_baseline_pct,
                "gain_vs_last_effective_pct": item.gain_vs_last_effective_pct,
                "action": item.action,
            }
            for item in proj.rounds
        ],
        "effective": proj.effective,
        "pending_approvals": list(proj.pending_approvals),
        "missing_facts": proj.missing_facts,
    }


def get_artifact(run_dir: Path, rel_path: str) -> dict[str, Any]:
    """出：产物内容（供 ``REQUEST {kind: "artifact"}`` 答复）。

    入：``run_dir`` run 目录、``rel_path`` run 目录内的**相对**路径。

    返回结构始终含 ``ok``：失败时 ``error`` 说明原因而非抛异常——读不到某份产物是
    常态（它可能还没产出），而抛异常会让整条只读通道崩掉。

    JSON 文件直接解析后返回；其余按文本返回并受 :data:`MAX_ARTIFACT_BYTES` 限制。
    """
    problem = _reject_path(rel_path)
    if problem:
        return {"ok": False, "path": rel_path, "error": problem}

    target = Path(run_dir) / rel_path
    try:
        if not target.is_file():
            return {"ok": False, "path": rel_path, "error": "产物不存在或不是文件"}
        size = target.stat().st_size
    except OSError as exc:
        return {"ok": False, "path": rel_path, "error": f"无法访问：{exc}"}

    if size > MAX_ARTIFACT_BYTES:
        return {
            "ok": False,
            "path": rel_path,
            "size_bytes": size,
            "error": (
                f"产物 {size} 字节，超过单次读取上限 {MAX_ARTIFACT_BYTES}——"
                "改用更有针对性的请求，或交由分析脚本处理"
            ),
        }

    try:
        text = target.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return {
            "ok": False,
            "path": rel_path,
            "size_bytes": size,
            "error": f"无法以 UTF-8 读取（可能是二进制交付件）：{exc}",
        }

    if target.suffix == ".json":
        try:
            return {"ok": True, "path": rel_path, "json": json.loads(text)}
        except json.JSONDecodeError as exc:
            return {
                "ok": False,
                "path": rel_path,
                "error": f"JSON 解析失败：{exc}",
                "text": text[:2048],
            }
    return {"ok": True, "path": rel_path, "size_bytes": size, "text": text}


def why_denied(
    store: StateStore, *, limit: int = 10, action_name: str | None = None
) -> list[dict[str, Any]]:
    """出：被拒历史（供 ``REQUEST {kind: "why_denied"}`` 答复）。

    入：``store`` 控制态、``limit`` 条数上限、``action_name`` 只看某个动作的。

    给 AI 看自己撞过哪些门。**两层都要**（#56，serial 26 实锤）：policy 层拒绝
    （词表/格式/阶段门禁，``policy_denial`` 事件）与 task 层拒收（agent 起源任务
    失败——提交校验在这层跑）是两道不同的门，只答前者时后者成了查询面盲区：
    serial 26 的会话查本口得「无新拒绝」，据此误诊「上一笔已接纳、库重建丢了它」，
    零 run_test 直提再吃同一个拒。task 层行带 ``source: "task"``、拒绝文本就在
    行里（``kind`` 即动作名，``action_name`` 同值便于过滤）。「证据不在查询面＝
    不存在」在提交通道的复发，本口补上。按规则名分组的意义在于区分"改了还撞"与
    "换个动作又撞同一条"——前者说明 hint 没说清，后者说明它没读 hint。
    """
    rows: list[dict[str, Any]] = []
    for row in store.events(event_type="policy_denial"):
        payload = row.get("payload") or {}
        if action_name and payload.get("action_name") != action_name:
            continue
        rows.append(
            {
                "seq": row.get("seq"),
                "phase": row.get("phase"),
                "round_no": row.get("round_no"),
                "intent_type": payload.get("intent_type"),
                "action_name": payload.get("action_name"),
                "rule": payload.get("rule"),
                "field": payload.get("field"),
                "hint": payload.get("hint"),
            }
        )
    # task 层拒收（#56）：经 om.agent_task_failures 单点取数（与投影失败提案节、
    # pending 拒收感知同一过滤），不在此再写一份。policy 行保留原有「最近 limit
    # 笔」语义，task 行由取数口限笔数，两层各自截尾
    rows = rows[-limit:]
    from msagent.tuner_orchestrator.phases import op_machine as om

    for row in om.agent_task_failures(store, limit=limit):
        if action_name and row.get("kind") != action_name:
            continue
        rows.append(
            {
                "source": "task",
                "phase": row.get("phase"),
                "round_no": row.get("round_no"),
                "action_name": row.get("kind"),
                "kind": row.get("kind"),
                "error": row.get("error"),
                "error_class": row.get("error_class"),
            }
        )
    return rows


class ContextReader:
    """把三个只读工具包成 :func:`~...intents.router.route` 的 ``reader`` 入参。

    入参 ``run_dir`` run 目录、``store`` 控制态、``phase`` / ``round_no`` 当前位置。

    它只是分派：``REQUEST`` 的 ``kind`` 词表已由门禁校验过，故此处不必再防非法取值，
    但仍对未实现的类别如实返回"尚未接入"而不是静默给空——**静默给空会让 AI 以为
    那份数据真的是空的**。
    """

    def __init__(
        self,
        run_dir: Path,
        store: StateStore,
        *,
        phase: str,
        round_no: int,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.store = store
        self.phase = phase
        self.round_no = round_no

    def __call__(self, kind: str, payload: dict[str, Any]) -> dict[str, Any]:
        """入：``kind`` 索取类别、``payload`` 请求 payload。出：答复数据。"""
        if kind == "state":
            return get_state(
                self.run_dir,
                phase=self.phase,
                round_no=self.round_no,
                store=self.store,
            )
        if kind == "artifact":
            return get_artifact(self.run_dir, str(payload.get("path") or ""))
        if kind == "why_denied":
            return {
                "denials": why_denied(
                    self.store, action_name=payload.get("action_name")
                )
            }
        if kind == "baseline":
            return get_artifact(self.run_dir, "baseline/baseline.json")
        if kind == "profile_manifest":
            return get_artifact(
                self.run_dir, f"round-{self.round_no}/profile_manifest.json"
            )
        if kind == "op_metrics":
            return self._op_metrics()
        return {
            "ok": False,
            "kind": kind,
            "error": f"{kind} 尚未接入只读通道（词表内但无实现）",
        }

    def _op_metrics(self) -> dict[str, Any]:
        """出：本轮算子级度量结果（由协调器派发的度量动作产出）。

        度量不可提案，但 AI 需要结果——这条就是那个结果的取处。缺失时如实说明是
        "尚未执行"而非返回空，两者的下一步完全不同。
        """
        records: list[dict[str, Any]] = []
        for row in self.store.tasks_by_state("succeeded"):
            if int(row.get("round_no") or 0) != self.round_no:
                continue
            kind = str(row.get("kind") or "")
            if not kind.startswith("op."):
                continue
            records.append(
                {"kind": kind, "metrics": self.store.task_metrics(row["task_id"])}
            )
        if not records:
            return {
                "ok": False,
                "error": "本轮尚无算子级度量结果——相应动作还没被派发执行",
            }
        return {"ok": True, "results": records}


# ---------------------------------------------------------------- 内部


def _reject_path(rel_path: str) -> str:
    """入：``rel_path`` 请求的路径。出：拒绝理由；可接受时为空串。

    与 PolicyGate 的路径沙箱同一套规则：只接受 run 目录内的相对路径。读取通道若能
    逃出 run 目录，"AI 无副作用"就只剩写入一侧成立了。
    """
    if not rel_path:
        return "未给出路径"
    text = rel_path.replace("\\", "/")
    if text.startswith("/") or (len(text) > 1 and text[1] == ":"):
        return "只接受 run 目录内的相对路径，不接受绝对路径"
    if ".." in PurePosixPath(text).parts:
        return "路径含 `..`，会读到 run 目录之外"
    if "~" in text:
        return "路径含 `~`，指向用户主目录"
    return ""


def request_kinds() -> tuple[str, ...]:
    """出：只读通道支持的索取类别（与 intent 词表同源）。"""
    return im.REQUEST_KINDS
