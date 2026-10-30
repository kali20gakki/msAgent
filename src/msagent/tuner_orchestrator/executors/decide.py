"""轮次判定的执行器（DECIDE 阶段）。

一个动作 ``decide.evaluate``：读取 run 目录下的基线与各轮产物，计算本轮的保留或
回退指令，以及整个 run 是继续还是结束。

判定逻辑位于 ``state/decision.py``，为纯函数且已在现网使用（原由 skill 脚本调用）。
本执行器只负责调用、落盘与声明产物，不重复实现任何判定规则——同一套判定在两处
实现必然漂移，而判定结论直接决定是否回退代码。

判定结果写入 ``state/verdict-N.json``，阶段谓词据其 ``action`` 字段路由到下一阶段。
三种结论对应三条出路：保留则继续下一轮，回退则先执行回退，无法判定则进入阻塞态
等待人工处置——后者不按"无收益"处理，两者的应对措施完全不同。
"""

from __future__ import annotations

import json
from typing import Any

from msagent.tuner_orchestrator.executors.base import (
    ERROR_CONTRACT,
    ExecutorDeps,
    artifact,
    failed,
    succeeded,
)
from msagent.tuner_orchestrator.state import decision
from msagent.tuner_orchestrator.tasks.model import RunnerContext, TaskResult

__all__ = ["evaluate", "register"]


def evaluate(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """计算本轮判定。

    入：``context.task.params`` 支持 ``max_rounds``（轮次上限）、``target_gain_pct``
    （目标收益）、``round_no``（判定结果的落盘序号）、``exhausted_entry``（池耗尽
    入口事实，10-30 拍板「候选池耗尽＝整体停」的运行期注入，见
    ``machine.decide_entry_exhausted``），以及判定库接受的其余口径参数。
    出：成功时产物为 ``state/verdict-N.json``，指标含判定动作、指令与理由；
    产物缺失或损坏导致判定无法进行时，判定库返回 ``blocked``，此处仍按成功落盘
    （阻塞是有效结论，须留痕），由阶段谓词据 ``action`` 决定进入阻塞态。
    """
    params: dict[str, Any] = context.task.params
    round_no = int(params.get("round_no", context.task.round_no))

    cli_params = {
        key: value
        for key, value in params.items()
        if key not in ("round_no", "resolved", "exhausted_entry")
    }
    # 池耗尽入口事实不是口径参数：单独传给判定库，不随 cli_params 外泄进口径回显
    exhausted_entry = bool(params.get("exhausted_entry"))

    try:
        verdict = decision.evaluate_from_root(
            deps.run_dir, cli_params, exhausted_entry=exhausted_entry
        )
    except Exception as exc:  # 判定库对损坏产物已有处置，此处只兜住意外
        return failed(
            f"判定执行失败：{type(exc).__name__}: {exc}"
            "——交人工：这是编排机器段判定脚手的意外故障，重试重提无用，"
            "须先修 decision 库或本轮产物后重跑",
            ERROR_CONTRACT,
        )

    payload = verdict.as_dict()
    output_path = deps.run_dir / "state" / f"verdict-{round_no}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    rel = output_path.relative_to(deps.run_dir).as_posix()
    directive = (verdict.round_directive or {}).get("directive")
    return succeeded(
        artifacts=[artifact(rel, "verdict")],
        metrics={
            "action": verdict.action,
            "directive": directive,
            "reason": verdict.reason,
            "warnings": list(verdict.warnings),
        },
        evidence=[{"path": rel, "fields": ["action", "round_directive"]}],
    )


def register(registry: Any, deps: ExecutorDeps) -> None:
    """入：``registry`` 执行器注册表、``deps`` 共用依赖。出：无（登记本模块的动作）。"""
    registry.register("decide.evaluate", lambda ctx: evaluate(ctx, deps))
