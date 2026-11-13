"""analysis.code_search：归因会话内的只读源码检索通道（刀B，S1-9）。

设计定位——analyst 的五件工具（get_state/get_artifact/why_denied/emit_intent/
analysis_run）里没有代码检索面：归因要答「热点算子的实现在哪、谁在用这个
kernel、dsl 词表门外那段代码长什么样」，此前只能走 analysis_run 写脚本扫树
——重、一次性、无幂等账。本通道补轻量的一档：**agent 调、机器执行、产出
落盘**，与 lab 同族（thin-trigger）——经同一条 ``Dispatcher.submit/execute``
复用门禁、幂等与审计，origin=coordinator，事件留痕，不抛异常，预算随实例。

与 lab 的分工：lab 是**算**（agent 自己写脚本算已采数据），本通道是**找**
（声明式子串检索，不写脚本）。与 caller_scan（operator 的反查）的分界：
那是算子语义面的标识符边界反查（谁调了选中算子），本通道是归因探索面的
字面子串检索（实现在哪、词表、用法示例），不绑定算子、不要求选中事实。

主权与防自证：检索命中的是**工程树的公开事实**，不是控制面测量——预览直接
回传、全量清单落 ``code-search/<task_id>.json``（get_artifact 可读），防自证
纪律不适用（与 lab 输出同口径）。命中清单是判读样本不是结论：入池排名的
score_pct 仍须引自控制面采集件，同 lab 的主权纪律。

**子串不是正则**（坑库「regex 转义多逃」家族——op.accuracy 三连死的同族
教训）：pattern 按字面量匹配，契约层把「给字面量」教死，执行器不做任何
pattern 语法解释。

**roots 由接线层显式给定**：哪几棵工程树对 analyst 可见是接线层的策略决定，
agent 不选树、本类不猜树（与 caller_scan 绑 work_dir 同一条「位置由控制面
绑定」纪律）。S1 未接线＝dormant：目录面（``agents/tools.py``）已声明取值域，
RoleSpec 未声明、无人构造本类——绑定窗随 analyst 面接线另定。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.policy import actions as ac
from msagent.tuner_orchestrator.tasks.model import (
    Task,
    make_idempotency_key,
    make_task_id,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from msagent.tuner_orchestrator.executors.base import ExecutorDeps
    from msagent.tuner_orchestrator.state.store import StateStore
    from msagent.tuner_orchestrator.tasks.dispatcher import Dispatcher

__all__ = [
    "CODE_SEARCH_BUDGET",
    "CODE_SEARCH_MAX_PATTERN_CHARS",
    "CodeSearchTools",
    "validate_code_search_inputs",
]

# 会话内检索次数上限的缺省。检索是廉价的探索迭代（换词、收窄、沿调用面上溯），
# 量级比 lab（20 次写脚本实验）与 caller_scan（3 次反查）都宽：12＝一个归因
# 会话里对两三个符号各查两三轮＋词表/用法面各一查的富余。同 pattern 同树集
# 幂等复用（复用也占预算，空转重按只烧预算），换词即新任务不占旧词的账
CODE_SEARCH_BUDGET = 12

# pattern 与 path_glob 的长度帽：检索的是符号/短句/过滤式，不是一段文本
CODE_SEARCH_MAX_PATTERN_CHARS = 256


def validate_code_search_inputs(
    pattern: Any, roots: Any, path_glob: Any
) -> tuple[dict[str, Any], str]:
    """入：三个原始参数。出：``(有效参数, 拒绝理由)``——理由非空即拒。

    触发层与执行器共用这一份校验（两套标准必漂移，漂移的那套会被当成权威）。
    roots 去重排序后才进 params：幂等键与任务行都要「同树集同序」，接线层给的
    顺序不该影响这是不是同一次检索。校验只管形态（类型/长度/非空），存在性
    由执行器逐树核对——树在不在盘是现场事实，不是参数契约。
    """
    if isinstance(pattern, bool) or not isinstance(pattern, str):
        return {}, "pattern 须是非空字符串（子串字面量，不是正则）"
    term = pattern.strip()
    if not term:
        return {}, "pattern 不能为空或纯空白（子串字面量，不是正则）"
    if len(term) > CODE_SEARCH_MAX_PATTERN_CHARS:
        return {}, (
            f"pattern 过长（{len(term)} > {CODE_SEARCH_MAX_PATTERN_CHARS}）"
            "——检索的是符号/短句，不是一段文本"
        )
    if not isinstance(roots, (list, tuple)) or not roots:
        return {}, "roots 须是非空序列（要检索的工程树集合，由接线层给定）"
    normalized: list[str] = []
    for item in roots:
        if isinstance(item, Path):
            text = str(item)
        elif isinstance(item, str) and item.strip():
            text = item.strip()
        else:
            return {}, f"roots 含非法项：{item!r}——每项须是工程树路径"
        normalized.append(text)
    unique = sorted(set(normalized))
    if not unique:
        return {}, "roots 去重后为空——至少要给一棵工程树"
    params: dict[str, Any] = {"pattern": term, "roots": unique}
    if path_glob is not None:
        if (
            isinstance(path_glob, bool)
            or not isinstance(path_glob, str)
            or not path_glob.strip()
        ):
            return {}, "path_glob 要么不给（全树），要么是非空的路径过滤式"
        if len(path_glob) > CODE_SEARCH_MAX_PATTERN_CHARS:
            return {}, (
                f"path_glob 过长（{len(path_glob)} > {CODE_SEARCH_MAX_PATTERN_CHARS})"
            )
        params["path_glob"] = path_glob.strip()
    return params, ""


class CodeSearchTools:
    """``analysis.code_search`` 的会话内触发器。

    构造后即可调用：``tools.search("flash_attn")``。每次 agent 调起一个新实例
    ——预算随实例走（族规）。**roots 在构造时由接线层显式给定**（哪几棵树可见
    是接线策略）；阶段门在 analyst 承接的两个相位（归因的探索面——与
    caller_scan 绑 CANDIDATE_EDIT 同形：检索只在它服务的那段流程里可用）。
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
        roots: Sequence[Path | str],
        budget: int = CODE_SEARCH_BUDGET,
    ) -> None:
        self._deps = deps
        self._store = store
        self._dispatcher = dispatcher
        self._run_dir = Path(run_dir)
        self._phase = phase
        self._round_no = round_no
        self._roots: list[str] = [str(item) for item in roots]
        self._budget = int(budget)
        self._used = 0

    def search(
        self, pattern: str, path_glob: str | None = None
    ) -> dict[str, Any]:
        """触发一次只读源码检索。

        入：``pattern`` 搜索子串（字面量，不是正则）、``path_glob`` 可选的路径
        过滤（fnmatch 形）。出：族规九键（``ok`` / ``status`` / ``tool`` /
        ``task_id`` / ``artifacts`` / ``error`` / ``hint`` / ``used`` /
        ``budget``）＋检索三键（``matches`` / ``truncated`` / ``preview``）。
        全量清单在 ``code-search/<task_id>.json``（``artifacts`` 带相对路径，
        get_artifact 可读）。不抛异常：阶段不符、超预算、契约不符、执行失败都
        如实返回 ``ok=False`` 与可操作指引——工具面抛异常会崩掉整个会话。
        """
        try:
            return self._trigger(pattern, path_glob)
        except Exception as exc:  # noqa: BLE001 - 工具契约：不抛
            return self._self_error(exc)

    # ------------------------------------------------------------ 内部

    def _phase_gate(self) -> dict[str, Any] | None:
        """阶段门：只在 analyst 承接的归因相位（F 蒸馏/G 派生）可用。别处触发把
        「源码检索」与流程位置搅在一起，拒（run_test/caller_scan 的门同形）。"""
        if self._phase in (pm.F_DISTILL, pm.G_PLAN):
            return None
        return self._refusal(
            "code_search 只在归因会话（F_DISTILL/G_PLAN）里可用，"
            f"当前是 {self._phase or '未记录'}",
            "本阶段不做源码检索——按「控制面此刻在等什么」一节行动",
            reason="phase",
        )

    def _trigger(self, pattern: Any, path_glob: Any) -> dict[str, Any]:
        """主干：阶段门 → 契约校验 → 预算门 → 构任务 → 派发执行 → 事件 →
        返回。"""
        gate = self._phase_gate()
        if gate is not None:
            return gate

        params, refusal = validate_code_search_inputs(
            pattern, self._roots, path_glob
        )
        if refusal:
            return self._refusal(
                refusal, "改对参数后重提——子串与帽子规则见工具说明",
                reason="contract",
            )

        if self._used >= self._budget:
            return self._refusal(
                f"本会话 code_search 已用 {self._used} 次（上限 {self._budget}）",
                "检索预算耗尽——已落盘清单用 get_artifact 复读即可；要找别的"
                "符号，基于已读到的命中面收敛搜索词，不必每个符号都扫一遍",
                reason="budget",
            )

        action = "analysis.code_search"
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
            # 幂等键盖全输入：pattern＋path_glob＋roots（已排序去重）。树集在
            # params 里（执行器要读它），键直接对 params 取指纹——任务行参数
            # 与机器通道同形，读账的人按 params 对账不被通道私键干扰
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
                f"检索任务 {task.task_id} 与已有任务行撞号，未执行——这是控制面"
                "内部异常，不是你的调用有问题",
                "原样重试一次；再撞就把 task_submit_refused 事件号报给人工",
                reason="duplicate_task_id",
            )
        # 审计键与 intent_* 分开（#55 同款纪律）：工具层被拒的调用也要有机器侧
        # 痕迹——「证据不在渲染面＝不存在」
        self._store.append_event(
            "code_search_triggered",
            {
                "tool": "code_search",
                "action": action,
                "task_id": task.task_id,
                "pattern": params["pattern"],
                "roots": len(params["roots"]),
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
        rel_result = None
        if result.ok and result.metrics.get("reused_from"):
            # 复用路径的产物位置由触发层重建（run_test/caller_scan 同款兜底）：
            # 复用 TaskResult 的 metrics 只有 reused_from，读数的入口不能因为
            # 复用而消失
            reused_from = str(result.metrics["reused_from"])
            rel_result = f"code-search/{reused_from}.json"
            previews = _previews_from_search_file(self._run_dir, reused_from)
        elif result.metrics:
            previews = {
                key: result.metrics.get(key)
                for key in ("matches", "truncated", "preview")
            }
            rel_result = result.metrics.get("search_file")

        reused = bool(result.ok and result.metrics.get("reused_from"))
        if result.status == "blocked":
            hint = "资源被占——稍后重试本次调用（不计入次数上限）"
        elif reused:
            hint = (
                "同 pattern＋树集幂等复用——清单在产物里（get_artifact 读）；"
                "改子串或 path_glob 才是新检索"
            )
        elif result.ok and previews.get("matches") == 0:
            hint = (
                "零命中也算成功——「树里没有」本身是证据；核一下子串拼写，或确认"
                "该符号确实不出现在这套树里再下结论"
            )
        elif result.ok and previews.get("truncated"):
            hint = (
                "命中数到帽被截断——清单是判读样本不是全量镜像；用 path_glob "
                "收窄范围或换更具体的子串再查"
            )
        elif result.ok:
            hint = (
                "检索跑完。全量清单在产物里（get_artifact 读，逐条给文件/行号/"
                "命中行）；要收窄给 path_glob，换更具体的子串再调即新检索"
            )
        else:
            hint = "读 error 里的说明修正后重试——被拒的说明都带着修法"
        if previews.get("reused_from"):
            hint = (
                "同 pattern＋树集幂等复用——清单在产物里（get_artifact 读）；"
                "改子串或 path_glob 才是新检索"
            )
        if result.ok and result.metrics.get("missing_roots"):
            missing = result.metrics["missing_roots"]
            hint = (hint or "") + (
                f"（有 {len(missing)} 棵树不在盘上，缺席面不在本清单覆盖内——"
                "missing_roots 点名在产物 stats 里）"
            )
        paths = [rel_result] if rel_result else []
        answer: dict[str, Any] = {
            "ok": result.ok,
            "status": result.status,
            "tool": "code_search",
            "task_id": task.task_id,
            "artifacts": paths,
            "error": result.error if not result.ok else None,
            "hint": hint,
            "used": self._used,
            "budget": self._budget,
        }
        previews.pop("reused_from", None)
        answer.update(previews)
        return answer

    def _refusal(self, error: str, hint: str, *, reason: str = "") -> dict[str, Any]:
        """入：拒绝说明、指引、原因。出：未派发的拒绝结果（#55 纪律：拒绝也留
        机器侧痕迹，离线复算分得清「会话没查」与「查了被门弹回」）。"""
        self._store.append_event(
            "code_search_refused",
            {"reason": reason, "used": self._used, "budget": self._budget},
            phase=self._phase,
            round_no=self._round_no,
        )
        return {
            "ok": False,
            "status": "refused",
            "tool": "code_search",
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
            "tool": "code_search",
            "task_id": "",
            "artifacts": [],
            "error": f"触发通道自身故障（{type(exc).__name__}: {exc}）",
            "hint": "这不是检索失败——可重试一次；仍如此则检查 get_state 的事实",
            "used": self._used,
            "budget": self._budget,
        }


def _previews_from_search_file(run_dir: Path, task_id: str) -> dict[str, Any]:
    """入：run 目录、被复用任务的 id。出：从盘上检索清单重建的三键预览。

    复用路径的 TaskResult.metrics 只有 ``reused_from``——读数的入口不能因为
    复用而消失（caller_scan/run_test 复用兜底同款）。
    """
    try:
        data = json.loads(
            (run_dir / "code-search" / f"{task_id}.json").read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError):
        return {}
    stats = data.get("stats") if isinstance(data.get("stats"), dict) else {}
    rows = data.get("matches") if isinstance(data.get("matches"), list) else []
    return {
        "matches": int(stats.get("matches", len(rows))),
        "truncated": bool(stats.get("truncated")),
        "preview": rows[:5],
    }
