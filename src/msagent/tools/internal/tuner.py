#!/usr/bin/python3
# -*- coding: utf-8 -*-
# -------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is part of the MindStudio project.
#
# MindStudio is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#    http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------

"""**退役档（SB1-5 摘注册留档）**：Tuner facade 的三个受限工具。

工具瘦身设计件（框架设计文档 747）的完整留档。注册面已于 SB1-5 全数
摘除：``agents/factory`` 不再导入本模块（注册与 ``impl:tuner:*`` 模块
映射同批拆除）、registry 的 facade 角色已删、Tuner.yml 与
TunerController.md 已物理删除——**本模块现役零导入者**。人面职能并入
监控壳 skill ``/tuner``（skills/monitor/tuner/：起跑/查状态/审批转达/
收工报告），脊柱 CLI（cli.py 12 子命令）保留为内部机制面。

留档而非删除的理由：三件工具物化了当年的真机教训——工具说明就地展开
契约、与角色说明同源不分叉（真机 27 条字段名错误换来的纪律）、pydantic
字段定名 ``config_path``（字段叫 ``config`` 会被 langchain 工具调用机制
当 RunnableConfig 吞掉，入参静默落默认值——实测）、对 orchestrator 的
import 一律惰性（factory 曾在模块级引用本模块，不把两万行调优编排链
拖进每个普通会话的导入路径）。

**tuner_run 为什么必须是 detached**（语义原文照录）：一轮调优是小时级
的事，同步执行会把会话整个挂死在协调器循环上。run/resume 一律经
:mod:`msagent.tuner_orchestrator.process` 转投子进程：立刻返回
``run_dir`` 与 pid，进度靠 ``tuner_status`` 轮询。process.py 是活面
（CLI pause/stop 在用）；``spawn_detached`` 现役无调用者，候未来 CLI
``--detach`` 形态收编。审批回填的人侧孪生＝``msagent tuner approve``。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field

__all__ = ["TUNER_FACADE_TOOLS", "TUNER_FACADE_TOOL_NAMES", "tuner_approve", "tuner_run", "tuner_status"]

_RUN_MODES = ("full_loop", "analysis_only", "operator_only")
_APPROVAL_POLICIES = ("approve", "reject", "error")


class _TunerRunArgs(BaseModel):
    """``tuner_run`` 的参数表（词表与 CLI 旗标同源）。"""

    action: Literal["run", "resume"] = Field(
        default="run",
        description="run 新起一轮调优；resume 续跑已停泊的 run（需给 run_dir）",
    )
    model: str | None = Field(
        default=None, description="模型名（action=run 必填；用于 run 目录命名与记录）"
    )
    run_dir: str | None = Field(
        default=None,
        description="run 目录；run 时缺省按模型名与时间戳生成，resume 时必填",
    )
    config_path: str = Field(
        default="e2e_config.yaml",
        description="e2e 配置文件路径（action=run；对应 CLI 的 --config 旗标）",
    )
    mode: Literal["full_loop", "analysis_only", "operator_only"] = Field(
        default="full_loop", description="意图模式：完整循环 / 仅分析 / 仅算子优化"
    )
    goal_pct: float = Field(default=5.0, description="目标收益百分比")
    budget_minutes: float | None = Field(
        default=None,
        description=(
            "时间预算（分钟）；缺省不设（与 CLI --budget-minutes 同口径，"
            "显式传值才开预算窗）"
        ),
    )
    max_rounds: int | None = Field(
        default=None,
        description=(
            "轮次上限；缺省不设（与 CLI --max-rounds 同口径：skill 模式停止条件"
            "对齐，不硬编码轮数，显式传值才开上限窗）"
        ),
    )
    dataset: str | None = Field(
        default=None, description="golden 问答数据集路径（精度底座；缺省用配置内默认）"
    )
    npu_devices: str | None = Field(default=None, description="覆盖可见卡号（如 0,1）")
    port: int | None = Field(default=None, description="覆盖服务端口")
    auto_agent: bool = Field(
        default=False,
        description="交接阶段自动调起角色 AI 会话（无人值守）；缺省停泊待人",
    )
    agent_approval: Literal["approve", "reject", "error"] = Field(
        default="approve",
        description="无人值守时图内审批策略：approve 放行可逆命令（不可逆命令仍被否决名单拦）、"
        "reject 一律回拒、error 不应答交人工",
    )
    unblock: bool = Field(
        default=False,
        description="resume 时解除阻塞态（仅在已排除阻塞原因后使用）",
    )
    dry_run: bool = Field(
        default=False,
        description="只规划不执行（仅 action=run）：打印将派发的首步即退，不触碰服务与卡；"
        "首次试跑建议先用它确认编排顺序",
    )


class _TunerStatusArgs(BaseModel):
    """``tuner_status`` 的参数表。"""

    run_dir: str = Field(description="run 目录")


class _TunerApproveArgs(BaseModel):
    """``tuner_approve`` 的参数表。"""

    run_dir: str = Field(description="run 目录")
    approval_id: str = Field(description="审批标识（tuner_status 的待决清单可见）")
    decision: Literal["approved", "denied"] = Field(
        description="审批决定；词表与控制态一致（超时判 timeout 由回收器写，不归人答）"
    )


@tool("tuner_run", args_schema=_TunerRunArgs)
async def tuner_run(**kwargs: Any) -> dict[str, Any]:
    """Detached 起（或续跑）一轮调优：立即返回 run_dir 与 pid，不等待完成。

    一轮调优是小时级的事——本工具转投独立子进程执行（会话断开 run 不死），
    进度用 tuner_status 轮询，或读 run 目录下 logs/run.log。参数与
    `msagent tuner run/resume` 旗标同源；action=run 时 model 必填，
    action=resume 时 run_dir 必填。返回 {run_dir, pid, log, argv}——argv
    是子进程实际收到的完整命令，复盘以此为准。
    """
    args = _TunerRunArgs(**kwargs)
    from msagent.tuner_orchestrator import process
    from msagent.tuner_orchestrator.cli import default_run_dir

    if args.action == "resume":
        if not args.run_dir:
            return {"error": "action=resume 需要给 run_dir"}
        run_dir = Path(args.run_dir)
        argv = ["tuner", "resume", str(run_dir)]
        if args.unblock:
            argv.append("--unblock")
    else:
        if not args.model:
            return {"error": "action=run 需要 model（用于目录命名与记录）"}
        run_dir = Path(args.run_dir) if args.run_dir else default_run_dir(args.model)
        if run_dir.exists() and any(run_dir.iterdir()):
            return {
                "error": f"run 目录已非空：{run_dir}；续跑请用 action=resume，新建请换目录"
            }
        argv = [
            "tuner",
            "run",
            "--model",
            args.model,
            "--run-dir",
            str(run_dir),
            "--config",
            args.config_path,
            "--mode",
            args.mode,
            "--goal",
            str(args.goal_pct),
        ]
        if args.max_rounds is not None:
            argv += ["--max-rounds", str(args.max_rounds)]
        if args.budget_minutes is not None:
            argv += ["--budget-minutes", str(args.budget_minutes)]
        if args.dataset:
            argv += ["--dataset", args.dataset]
        if args.npu_devices:
            argv += ["--npu-devices", args.npu_devices]
        if args.port is not None:
            argv += ["--port", str(args.port)]
        if args.dry_run:
            argv.append("--dry-run")
    if args.auto_agent:
        argv.append("--auto-agent")
    argv += ["--agent-approval", args.agent_approval]

    info = process.spawn_detached(argv, run_dir=run_dir)
    return {
        "run_dir": str(info.run_dir),
        "pid": info.pid,
        "log": str(info.log_path),
        "argv": list(info.argv),
    }


@tool("tuner_status", args_schema=_TunerStatusArgs)
async def tuner_status(*, run_dir: str) -> dict[str, Any]:
    """读一个 run 的当前状态：阶段、轮号、停止原因、任务计数、待决审批、进程活度。

    与 `msagent tuner status --json` 同一份投影，另加 facade 自己的视图键：
    pending_approval_details（每个待决审批的类型与内容，答审批前先看这里）、
    process_alive（run.pid 所指进程是否还在——进程死了不等于 run 完了，
    正常结束的进程也不在了，推进与结束看 stop_reason 与日志）。
    """
    from msagent.tuner_orchestrator import process
    from msagent.tuner_orchestrator.cli import status_payload
    from msagent.tuner_orchestrator.state.store import StateStore

    path = Path(run_dir)
    if not path.is_dir():
        return {"error": f"run 目录不存在：{run_dir}"}
    if not (path / "state" / "coordinator.db").is_file():
        return {"error": f"{run_dir} 下没有控制态数据库，可能不是 run 目录"}
    store = StateStore(path, path.name)
    try:
        payload = status_payload(store)
        if payload is None:
            return {"error": f"{run_dir} 下没有 run 记录"}
        pending = [
            {
                "approval_id": row.get("approval_id"),
                "kind": row.get("kind"),
                "payload": row.get("payload_json"),
                "requested_at": row.get("requested_at"),
            }
            for row in store.pending_approvals()
        ]
    finally:
        store.close()
    payload["pending_approval_details"] = pending
    payload["process_alive"] = process.run_process_alive(path)
    return payload


@tool("tuner_approve", args_schema=_TunerApproveArgs)
async def tuner_approve(*, run_dir: str, approval_id: str, decision: str) -> dict[str, Any]:
    """对一个待决审批作出决定（approved / denied）。

    审批标识先从 tuner_status 的待决清单取；不在清单上（已判定或不存在）
    会如实报错并附当前待决。决定落控制态后立即生效，等审批的动作在下一
    个 tick 继续推进——本工具只写决定，不驱动循环。
    """
    from msagent.tuner_orchestrator.state.store import StateStore

    path = Path(run_dir)
    if not path.is_dir():
        return {"error": f"run 目录不存在：{run_dir}"}
    if not (path / "state" / "coordinator.db").is_file():
        return {"error": f"{run_dir} 下没有控制态数据库，可能不是 run 目录"}
    store = StateStore(path, path.name)
    try:
        pending = {row["approval_id"]: row for row in store.pending_approvals()}
        if approval_id not in pending:
            current = "、".join(pending) or "无"
            return {
                "error": f"{approval_id} 不在待决清单（已判定或不存在）；当前待决：{current}"
            }
        store.decide_approval(approval_id, decision, by="facade")
        remaining = [row["approval_id"] for row in store.pending_approvals()]
    finally:
        store.close()
    return {
        "approval_id": approval_id,
        "decision": decision,
        "remaining_pending": remaining,
    }


TUNER_FACADE_TOOLS = [tuner_run, tuner_status, tuner_approve]
TUNER_FACADE_TOOL_NAMES = frozenset({"tuner_run", "tuner_status", "tuner_approve"})
