"""``tuner`` 命令的实现：run / status / events / resume / replay / report 等。

命令对应优化循环的几种操作：

- ``run`` 新建一次 run 并驱动循环，直至结束、阻塞或到达交接点。
- ``status`` 读取控制态，显示当前阶段、各阶段历史、任务统计与待决审批。
- ``events`` 读事件流（SQLite 可索引、jsonl 可尾随），``--follow`` 持续输出新增事件。
- ``resume`` 从控制态恢复后继续驱动。中断恢复、以及 AI 会话完成交接阶段后的续跑
  都用它——恢复前先经校准清理残留。
- ``replay`` 用事件流中记录的判定输入重算每次迁移，与当时的结论比对。结论不一致
  说明判定逻辑已变更，据此可定位哪一次迁移受影响。
- ``report`` 打印 run 已产出的人读报告（终报优先，否则最新一轮的投射报告）。
- ``pause`` 协作式停泊：控制文件 + tick 边界生效（tick 可长，等不及用 ``stop``）；
  ``stop`` 硬停机闸：立即终止 run 进程，善后交给下次 resume 的校准环节。
- ``retire`` 退役清理：run 停下之后，按它自己记的账收走树上的改动与包内构建
  产物（账外一律不动、只报告；产物面缺省只盘点，``--purge`` 才删）。

命令本身不含判定或编排逻辑，只负责参数解析、构造协调器与结果呈现。循环为同步
实现（sqlite、子进程、HTTP 调用皆同步），在异步的命令行入口中经线程执行，避免
长时间占住事件循环。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any, Iterator

from msagent.cli.theme import console
from msagent.tuner_orchestrator import process
from msagent.tuner_orchestrator import retire as retire_mod
from msagent.tuner_orchestrator.agents.projection import project
from msagent.tuner_orchestrator.agents import registry as reg
from msagent.tuner_orchestrator.agents import session_config as sc
from msagent.tuner_orchestrator.domains.registry import BUILTIN_AGENTS
from msagent.tuner_orchestrator.phases import handoff
from msagent.tuner_orchestrator.agents.prompts import render_handoff, render_role
from msagent.tuner_orchestrator.coordinator import Coordinator, RunOutcome
from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.phases.predicates import decide_next_phase
from msagent.tuner_orchestrator.state.store import StateStore

__all__ = ["add_tuner_parser", "handle_tuner_command"]

# run 目录的默认命名：tuner-<模型名>-<时间戳>
RUN_DIR_PREFIX = "tuner"

# 停止原因的中文说明，供命令行输出
STOP_REASON_TEXT = {
    "closed": "已结束",
    "blocked": "已阻塞，需人工处置",
    "handoff": "到达交接点，待 AI 会话接管",
    "stalled": "停滞：无任务可派且出口条件未满足",
    "budget_exhausted": "已达时间预算",
    "tick_limit": "已达 tick 上限",
    "paused": "已暂停（收到暂停请求，在 tick 边界停泊）",
}


def add_tuner_parser(subparsers: Any) -> None:
    """注册 ``tuner`` 子命令。

    入：``subparsers`` 顶层解析器的子命令集合。出：无。
    """
    parser = subparsers.add_parser(
        "tuner", help="Model-level tuning orchestration (run/status/resume/replay/approve)"
    )
    actions = parser.add_subparsers(
        dest="tuner_action",
        metavar="{run,status,events,resume,retest,replay,handoff-prompt,code-id,"
        "approve,report,pause,stop}",
    )

    run_parser = actions.add_parser("run", help="Start a new tuning run")
    run_parser.add_argument(
        "--model", required=True, help="模型名（用于 run 目录命名与记录）"
    )
    run_parser.add_argument(
        "--config", default="e2e_config.yaml", help="e2e 配置文件路径"
    )
    run_parser.add_argument(
        "--run-dir", default=None, help="run 目录（默认按模型名与时间戳生成）"
    )
    run_parser.add_argument(
        "--mode",
        default="full_loop",
        choices=("full_loop", "analysis_only", "operator_only"),
        help="意图模式：完整循环 / 仅分析 / 仅算子优化",
    )
    run_parser.add_argument("--goal", type=float, default=5.0, help="目标收益百分比")
    run_parser.add_argument(
        "--budget-minutes",
        type=float,
        default=None,
        help=(
            "时间预算（分钟）；缺省不设（与 skill 模式同口径：无墙钟截断，"
            "显式传值才开预算窗，resume 按 runs 表登记值重臂）"
        ),
    )
    run_parser.add_argument(
        "--max-rounds",
        type=int,
        default=None,
        help=(
            "轮次上限；缺省不设（与 skill 模式停止条件同口径：不硬编码轮数，"
            "靠 goal/候选耗尽/连续无收益判定停止，显式传值才开上限窗）"
        ),
    )
    run_parser.add_argument(
        "--dataset", default=None, help="golden 问答数据集路径（精度底座）"
    )
    run_parser.add_argument("--npu-devices", default=None, help="覆盖可见卡号")
    run_parser.add_argument("--port", type=int, default=None, help="覆盖服务端口")
    run_parser.add_argument(
        "--skip-domains",
        default=None,
        help=(
            "跳过已接入的域 agent（逗号分隔；缺省全跑；kernel 不可跳过；"
            "名单随 run 入库、resume 自动沿用）"
        ),
    )
    run_parser.add_argument(
        "--max-ticks", type=int, default=1000, help="tick 数上限（防御性）"
    )
    run_mode = run_parser.add_mutually_exclusive_group()
    run_mode.add_argument(
        "--dry-run", action="store_true", help="只规划不执行，打印将派发的首步"
    )
    run_mode.add_argument(
        "--detach",
        action="store_true",
        help=(
            "转投后台进程执行并立即返回（与 --dry-run 互斥：预览是前台语义，"
            "后台日志无人看）。进度走 status／events"
        ),
    )
    run_parser.add_argument(
        "--runs-root",
        default=None,
        help=(
            "run 区根目录（在其下生成 tuner-<模型>-<时间戳>）；缺省＝当前目录。"
            "目录解析是父侧一次性职责，不进 intent、不传子进程"
        ),
    )
    run_parser.add_argument(
        "--json", action="store_true", dest="as_json", help="以 JSON 输出"
    )
    run_parser.add_argument(
        "--auto-agent",
        action="store_true",
        help="交接阶段自动调起对应角色的 AI 会话（默认关闭，由人接管）",
    )
    run_parser.add_argument(
        "--agent-max-turns",
        type=int,
        default=None,
        help="单次调起的图执行步数上限（缺省按角色取，归因类 120）",
    )
    run_parser.add_argument(
        "--agent-run-test-budget",
        type=int,
        default=None,
        help="单会话 run_test 测量次数上限（P2.7；缺省不设，"
        "显式传值才启用，只对 operator 生效）",
    )
    run_parser.add_argument(
        "--agent-approval",
        default="approve",
        choices=("approve", "reject", "error"),
        help=(
            "非交互审批策略：approve 自动放行（不可逆命令仍被否决名单拦）、"
            "reject 一律回拒、error 不应答按失败交人工（缺省 approve）"
        ),
    )

    status_parser = actions.add_parser("status", help="Show run status")
    status_parser.add_argument("run_dir", help="run 目录")
    status_parser.add_argument(
        "--json", action="store_true", dest="as_json", help="以 JSON 输出"
    )

    resume_parser = actions.add_parser(
        "resume", help="Resume an interrupted or handed-off run"
    )
    resume_parser.add_argument("run_dir", help="run 目录")
    resume_parser.add_argument(
        "--max-ticks", type=int, default=1000, help="tick 数上限"
    )
    resume_parser.add_argument(
        "--unblock",
        action="store_true",
        help=(
            "解除阻塞态后继续（仅在已排除阻塞原因后使用）。解除即失败账分界点："
            "熔断计数自此重起——人工断言条件已变，旧失败不压新条件头上；量具类"
            "失败重试中同量具两连败会先停派并把修法递给 agent 会话"
        ),
    )
    resume_parser.add_argument(
        "--accept-artifact",
        action="append",
        default=None,
        metavar="REL_PATH",
        help=(
            "人工复核后按当前内容重登记产物摘要（可重复，配合 --unblock）。"
            "用于门禁报'产物已被改动'而改动确属授权修正的场合"
        ),
    )
    resume_parser.add_argument(
        "--auto-agent",
        action="store_true",
        help="交接阶段自动调起对应角色的 AI 会话（默认关闭，由人接管）",
    )
    resume_parser.add_argument(
        "--agent-max-turns",
        type=int,
        default=None,
        help="单次调起的图执行步数上限（缺省按角色取，归因类 120）",
    )
    resume_parser.add_argument(
        "--agent-run-test-budget",
        type=int,
        default=None,
        help="单会话 run_test 测量次数上限（P2.7；缺省不设，"
        "显式传值才启用，只对 operator 生效）",
    )
    resume_parser.add_argument(
        "--agent-approval",
        default="approve",
        choices=("approve", "reject", "error"),
        help=(
            "非交互审批策略：approve 自动放行（不可逆命令仍被否决名单拦）、"
            "reject 一律回拒、error 不应答按失败交人工（缺省 approve）"
        ),
    )
    resume_parser.add_argument(
        "--detach",
        action="store_true",
        help=(
            "转投后台进程执行并立即返回（起跑前探活：活进程在场即拒，"
            "防双驱动写同一控制态）。进度走 status／events"
        ),
    )
    resume_parser.add_argument(
        "--json", action="store_true", dest="as_json", help="以 JSON 输出"
    )
    # 域 agent 跳过名单不走 resume 旗标：名单随 run 的 intent_json 落库、
    # resume 自动沿用（改名单＝对运行中 run 的干预，走手工改库流程）

    retest_parser = actions.add_parser(
        "retest",
        help="Retest both sides in one window after a BLOCKED_ENV park",
    )
    retest_parser.add_argument(
        "run_dir",
        help="run 目录（须停在 BLOCKED_ENV；重测本身只清通路，重走由 resume 驱动）",
    )
    retest_parser.add_argument(
        "--json", action="store_true", dest="as_json", help="以 JSON 输出"
    )

    replay_parser = actions.add_parser(
        "replay", help="Recompute past transitions from events"
    )
    replay_parser.add_argument("run_dir", help="run 目录")
    replay_parser.add_argument(
        "--json", action="store_true", dest="as_json", help="以 JSON 输出"
    )

    prompt_parser = actions.add_parser(
        "handoff-prompt", help="Print the handoff prompt for the current phase"
    )
    prompt_parser.add_argument("run_dir", help="run 目录")
    prompt_parser.add_argument(
        "--phase", default=None, help="覆盖阶段（默认取控制态里的当前阶段）"
    )
    prompt_parser.add_argument(
        "--round", type=int, default=None, dest="round_no", help="覆盖轮号"
    )
    prompt_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="输出状态投影而非提示词文本（排查投影本身用）",
    )
    prompt_parser.add_argument(
        "--out", default=None, help="写入文件而非打印（便于直接喂给会话）"
    )

    code_parser = actions.add_parser(
        "code-id", help="Print the identity of the installed code actually imported"
    )
    code_parser.add_argument(
        "--expect",
        default=None,
        action="append",
        metavar="TEXT",
        help=(
            "断言这段文本出现在装好的 msagent 包源码里（与 code_id 同覆盖）；"
            "可多次给出，有一项不在即退出码 1。"
            "用于『装完先验装进去的是什么』——验仓库不算验安装"
        ),
    )
    code_parser.add_argument(
        "--json", action="store_true", dest="as_json", help="以 JSON 输出"
    )

    approve_parser = actions.add_parser(
        "approve", help="对待决审批落人面决定（/tuner 审批转达的回填入口）"
    )
    approve_parser.add_argument("run_dir", help="run 目录")
    approve_parser.add_argument("approval_id", help="审批标识（status 的待决清单可见）")
    approve_parser.add_argument(
        "decision",
        choices=("approved", "denied"),
        help="审批决定（与 store 的词表一致：reconciler 的超时判为 timeout，不归人答）",
    )
    approve_parser.add_argument(
        "--json", action="store_true", dest="as_json", help="以 JSON 输出"
    )

    events_parser = actions.add_parser(
        "events", help="Show the event stream (append-only, followable)"
    )
    events_parser.add_argument("run_dir", help="run 目录")
    events_parser.add_argument(
        "--type",
        default=None,
        dest="event_type",
        help="只看该类型事件（phase_decision / task_done / run_stopped…）",
    )
    events_parser.add_argument(
        "--since",
        type=int,
        default=0,
        dest="since_seq",
        help="只取序号大于它的事件（follow 游标；配合 status 里记下的最后序号续看）",
    )
    events_parser.add_argument(
        "--limit", type=int, default=1000, help="条数上限（非 follow 模式）"
    )
    events_parser.add_argument(
        "--follow",
        action="store_true",
        help="打印完已有事件后持续尾随新增（Ctrl-C 退出）；跟随的是 jsonl 文件",
    )
    events_parser.add_argument(
        "--json", action="store_true", dest="as_json", help="逐行以 JSON 输出"
    )

    follow_parser = actions.add_parser(
        "follow",
        help="Live terminal view of a run (baseline/profile/kernel agent progress)",
    )
    follow_parser.add_argument("run_dir", help="run 目录")
    follow_parser.add_argument(
        "--observe-only",
        action="store_true",
        help="纯观察模式：只挂既有 run 渲染，不拉起子进程（Ctrl-C 只退观察）",
    )
    follow_parser.add_argument(
        "run_args",
        nargs=argparse.REMAINDER,
        help="（非观察模式）透传给 tuner run 的参数：--model/--config 等"
        "——透传参数须以 -- 分隔（follow <run_dir> -- --model X …），"
        "否则会被本命令的旗标解析吞占",
    )

    report_parser = actions.add_parser(
        "report", help="Show the run's human-readable reports"
    )
    report_parser.add_argument("run_dir", help="run 目录")
    report_parser.add_argument(
        "--round",
        type=int,
        default=None,
        dest="round_no",
        help="看指定轮的投射报告（缺省：终报优先，否则最新一轮）",
    )
    report_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="以 JSON 输出（路径与正文），而非直接打印报告原文",
    )

    pause_parser = actions.add_parser(
        "pause", help="Request a graceful pause at the next tick boundary"
    )
    pause_parser.add_argument("run_dir", help="run 目录")
    pause_parser.add_argument(
        "--json", action="store_true", dest="as_json", help="以 JSON 输出"
    )

    stop_parser = actions.add_parser(
        "stop", help="Terminate the run process now (emergency brake)"
    )
    stop_parser.add_argument("run_dir", help="run 目录")
    stop_parser.add_argument(
        "--grace",
        type=float,
        default=10.0,
        help="POSIX 上 SIGTERM 后等进程退出的宽限秒数（超时 SIGKILL）；"
        "Windows 对非子进程没有温和信号，直接终止",
    )
    stop_parser.add_argument(
        "--json", action="store_true", dest="as_json", help="以 JSON 输出"
    )

    retire_parser = actions.add_parser(
        "retire",
        help="退役清理：按 run 记的账收走树改动与包内构建产物（账外不动、只报告）",
    )
    retire_parser.add_argument("run_dir", help="run 目录")
    retire_parser.add_argument(
        "--json", action="store_true", dest="as_json", help="以 JSON 输出"
    )
    retire_parser.add_argument(
        "--purge",
        action="store_true",
        help="连包内构建产物一并删除（缺省只盘点报告；csrc 链 stamp 记的产物按"
        " mtime 分界，已被后续构建覆盖的不动）",
    )
    retire_parser.add_argument(
        "--provenance-root",
        action="append",
        default=None,
        metavar="DIR",
        help="同构产物目录的对照路径（可多次）：账外文件在该目录下同名在位＝"
        "出厂标配嫌疑、报告点名勿删（别的机器/容器/安装面的同名产物目录；"
        "170606 事故实录：rm -rf 整目录删掉的正是这类件）",
    )


async def handle_tuner_command(args: argparse.Namespace) -> int:
    """分派 ``tuner`` 的子动作。

    入：``args`` 已解析参数。出：进程退出码（0 成功，1 失败或阻塞，2 用法错误）。
    """
    action = getattr(args, "tuner_action", None)
    if action == "run":
        return await asyncio.to_thread(_run, args)
    if action == "status":
        return _status(args)
    if action == "resume":
        return await asyncio.to_thread(_resume, args)
    if action == "retest":
        return _retest(args)
    if action == "replay":
        return _replay(args)
    if action == "handoff-prompt":
        return _handoff_prompt(args)
    if action == "code-id":
        return _code_id(args)
    if action == "approve":
        return _approve(args)
    if action == "events":
        return _events(args)
    if action == "follow":
        return _follow(args)
    if action == "report":
        return _report(args)
    if action == "pause":
        return _pause(args)
    if action == "stop":
        return _stop(args)
    if action == "retire":
        return await asyncio.to_thread(_retire, args)
    console.print_error(
        "请指定子命令：run / status / events / resume / retest / replay /"
        " handoff-prompt / code-id / approve / report / pause / stop / retire"
    )
    return 2


# ---------------------------------------------------------------- run


def _run(args: argparse.Namespace) -> int:
    """新建一次 run 并驱动循环。

    入：``args`` run 子命令参数。出：退出码。
    循环为同步实现，本函数在线程中执行，故可直接阻塞。
    """
    run_dir = _resolve_new_run_dir(args)
    if run_dir.exists() and any(run_dir.iterdir()):
        console.print_error(
            f"run 目录已非空：{run_dir}\n"
            "若要继续此前的 run 请用 `msagent tuner resume`，新建请换目录"
        )
        return 1
    run_dir.mkdir(parents=True, exist_ok=True)
    # 监控壳 skill 装进 run 目录（SB1-4）：人面 Claude 会话（cwd＝run 目录）
    # 即见 /tuner；幂等 fail-soft，缺席不拦起跑
    sc.materialize_monitor_skill(run_dir)
    # detach：子进程跑现行前台路径零改，父侧起跑后即返回
    if args.detach:
        return _detach(args, run_dir, _run_child_argv(args, run_dir))

    params = {**_build_params(args), **_agent_params(args, run_dir)}
    coordinator = Coordinator(run_dir, run_dir.name, params=params)
    try:
        if args.dry_run:
            return _dry_run(coordinator)
        if not getattr(args, "as_json", False):
            console.print(f"run 目录：{run_dir}")
            budget_text = (
                f"{args.budget_minutes:g} 分钟"
                if args.budget_minutes is not None
                else "不设"
            )
            console.print(f"意图：{args.mode}，目标 +{args.goal}%，预算 {budget_text}")
        # 缺省不设预算（11-05 用户直令，与 skill 模式同口径：无墙钟截断）。
        # deadline=None 时调起走裸 await——挂死防护回归 events 盯守/杀进程兜底
        # （runner.py 挂死实录）；真要长跑无人值守，显式传值开窗或另配请求级
        # 看门狗（skill 线启示①，挂账候选）。
        deadline = (
            time.monotonic() + args.budget_minutes * 60
            if args.budget_minutes is not None
            else None
        )
        outcome = coordinator.run(max_ticks=args.max_ticks, deadline=deadline)
        if getattr(args, "as_json", False):
            print(json.dumps(_outcome_payload(outcome, run_dir), ensure_ascii=False))
        else:
            _report_outcome(outcome, run_dir)
        # paused 与 closed/handoff 同组：它是预期操作的结果，不是失败
        return 0 if outcome.stop_reason in ("closed", "handoff", "paused") else 1
    finally:
        coordinator.close()


def _build_params(args: argparse.Namespace) -> dict[str, Any]:
    """入：``args`` run 子命令参数。出：协调器的 run 级参数字典。

    run 级输入（配置路径、数据集、卡号、端口、轮次上限）一律写进 ``intent`` 内层，
    再从中展开到顶层供本次进程使用。两者同源，故 ``resume`` 从控制态读回 intent 后
    能得到与首次运行完全一致的参数——若只写在顶层，这些值不会随 intent 持久化，
    恢复后会静默丢失。
    """
    intent = {
        "mode": args.mode,
        "goal": {"target_gain_pct": args.goal},
        "budget_minutes": args.budget_minutes,
        "user_goal": f"吞吐提升 {args.goal}%",
        "config": args.config,
        "custom_dataset_path": args.dataset,
        "npu_devices": args.npu_devices,
        "port": args.port,
        "max_rounds": args.max_rounds,
        "skip_domains": _parse_skip_domains(getattr(args, "skip_domains", None)),
    }
    return {"model": args.model, "intent": intent, **_expand_intent(intent)}


def _parse_skip_domains(raw: str | None) -> tuple[str, ...]:
    """入：``--skip-domains`` 原始值（逗号分隔；缺省空）。出：核验后的名单元组。

    名字不在已接入登记表内＝用法错误（exit 2）——不带着错误名单跑；
    kernel 不可跳过（主流程入口/出口点，不是可选阶段）。
    """
    if not raw:
        return ()
    names = []
    for token in raw.split(","):
        name = token.strip()
        if not name:
            continue
        if name not in BUILTIN_AGENTS:
            raise SystemExit(
                f"tuner: --skip-domains 名字不在已接入登记表内：{name!r}"
                f"（已接入：{sorted(BUILTIN_AGENTS)}）"
            )
        if name == "kernel":
            raise SystemExit(
                "tuner: kernel 不可跳过——它是主流程的入口/出口点，不是可选域"
            )
        if name not in names:
            names.append(name)
    return tuple(names)


def _expand_intent(intent: dict[str, Any]) -> dict[str, Any]:
    """入：``intent`` 意图字典。出：阶段处理器直接读取的顶层参数。

    展开而非让处理器逐层取值：处理器只认顶层键，意图的内部结构不应渗透到各阶段。
    """
    goal = intent.get("goal") or {}
    return {
        "intent_mode": intent.get("mode", "full_loop"),
        "budget_minutes": intent.get("budget_minutes"),
        "target_gain_pct": goal.get("target_gain_pct"),
        "config": intent.get("config", "e2e_config.yaml"),
        "custom_dataset_path": intent.get("custom_dataset_path"),
        "npu_devices": intent.get("npu_devices"),
        "port": intent.get("port"),
        "max_rounds": intent.get("max_rounds"),
        # 折算报告的 run 级配置（115修 A 的注入面）：五键的值在调优阶段收口
        # 后才已知，故不走 run 子命令的 CLI 旗、随 intent_json 落库——resume
        # 经此展开进顶层参数，handler 派发与 EV-4 谓词同读 self.params。显式段
        # 缺席时推算兜底接手（结构口刀，11-02）；段缺×盘上也缺的双缺席，
        # EV-4 才 BLOCKED 报人
        "projection": intent.get("projection"),
        # 域 agent 跳过名单（登记表方案 §3.2）：随 intent 落库、resume 自动
        # 沿用；键缺席（老 run）＝None＝全跳过——coordinator._domain_registry
        # 按此判。**不可坍缩成空元组**：`None or ()` 会抹掉「键缺席」与
        # 「键在场但给空名单」两种形态的区分，老 run 会被误判成新 run
        # 全配（真机实锤：resume --unblock 回 KERNEL 内层相位时误判已接入
        # kernel agent、入口钩尝试物化 brief 缺材料而二次 BLOCKED）。
        "skip_domains": (
            tuple(intent["skip_domains"])
            if "skip_domains" in intent and intent["skip_domains"] is not None
            else None
        ),
    }


def _agent_params(args: argparse.Namespace, run_dir: Path) -> dict[str, Any]:
    """入：``args`` 子命令参数、``run_dir`` run 目录。出：自动调起相关的 run 级参数。

    **这两项刻意不进 ``intent``。** intent 会被持久化进控制态，而 ``agent_runner``
    是可调用对象、本就不可序列化；更要紧的是：**自动调起应当是每次调用的显式选择，
    而不是粘在 run 上的属性**——若它随 intent 持久化，某次加了开关之后的每一次
    ``resume`` 都会悄悄起会话，而敲 resume 的人未必知道。

    故 ``resume`` 要再开一次自动调起，必须再给一次 ``--auto-agent``。
    """
    if not getattr(args, "auto_agent", False):
        return {}
    from msagent.tuner_orchestrator.agents.runner import build_critic, build_runner

    params: dict[str, Any] = {
        "auto_agent": True,
        # claude 底座（SB1-3）：会话配置三件套从 AgentRequest 自带信息解析
        # （角色说明/工具配给看角色名、skill 物化看 run 目录），runner 不再
        # 收装配根；critic 的一次性会话仍需落点，给装配根。
        "agent_runner": build_runner(),
        # 独立审查者。**与自动调起同一个开关**：两者都要起会话、都要花预算，而
        # 没有审查者时审查门禁按 reject 拦住（无人审查时默认不合入），故不开自动
        # 调起时算子调优阶段本来就停在人工接管，不会凭空少一道门禁。
        "critic": build_critic(working_dir=run_dir.parent),
    }
    # 步数上限：缺省按角色取（见 RoleSpec.max_turns），此处只提供一次性覆盖。
    # 与 --auto-agent 同样不进 intent：它是本次调用的选择，不是 run 的属性。
    turns = getattr(args, "agent_max_turns", None)
    if turns:
        params["agent_max_turns"] = int(turns)
    # run_test 测量预算（P2.7）：与步数上限同层的护栏、同款一次性语义——缺省
    # 不设（tasks/run_test.py，11-07 与 skill 对齐），此处显式给值才设帽；
    # 预算随触发器实例走，跨调起不累计
    budget = getattr(args, "agent_run_test_budget", None)
    if budget:
        params["agent_run_test_budget"] = int(budget)
    # 审批策略同样只随本次调用走：缺省 approve（无人值守等不来人），error 用于
    # 想让审批挂起、由人接管处置的场合。
    policy = getattr(args, "agent_approval", None)
    if policy:
        params["agent_approval"] = str(policy)
    return params


def default_run_dir(model: str, *, runs_root: Path | None = None) -> Path:
    """入：``model`` 模型名、``runs_root`` run 区根（缺省＝当前目录）。
    出：``tuner-<模型>-<时间戳>`` 形式的 run 目录路径。

    detached 起跑方（CLI ``--detach`` 或 /tuner 监控壳的 nohup 配方——两者
    都是这条 CLI）生成目录后经 ``--run-dir`` 显式传给子进程，否则它不知道
    子进程会落在哪。
    """
    safe = "".join(c if c.isalnum() or c in "-_." else "-" for c in model)
    root = Path(runs_root) if runs_root is not None else Path.cwd()
    return root / f"{RUN_DIR_PREFIX}-{safe}-{time.strftime('%Y%m%d%H%M%S')}"


def _resolve_new_run_dir(args: argparse.Namespace) -> Path:
    """出：新 run 的目录——显式 ``--run-dir`` ＞ ``--runs-root`` 下生成 ＞ cwd。"""
    if args.run_dir:
        return Path(args.run_dir)
    runs_root = getattr(args, "runs_root", None)
    if runs_root:
        return default_run_dir(args.model, runs_root=Path(runs_root))
    return default_run_dir(args.model)


def _run_child_argv(args: argparse.Namespace, run_dir: Path) -> list[str]:
    """出：detach 子进程的 run 子命令 argv（不含程序名前缀）。

    与前台同一子命令与旗标；``--detach`` 剥离，目录以解析后的绝对路径显式
    传子（``--runs-root`` 不进子进程——目录解析是父侧一次性职责）。
    """
    argv = [
        "tuner", "run", "--model", args.model, "--run-dir", str(run_dir.resolve()),
    ]
    for flag, value in (
        ("--config", args.config),
        ("--mode", args.mode),
        ("--goal", args.goal),
        ("--budget-minutes", args.budget_minutes),
        ("--max-rounds", args.max_rounds),
        ("--dataset", args.dataset),
        ("--npu-devices", args.npu_devices),
        ("--port", args.port),
        ("--max-ticks", args.max_ticks),
        ("--agent-max-turns", args.agent_max_turns),
        ("--agent-run-test-budget", args.agent_run_test_budget),
        ("--agent-approval", args.agent_approval),
    ):
        if value is not None:
            argv += [flag, str(value)]
    if args.auto_agent:
        argv.append("--auto-agent")
    return argv


def _resume_child_argv(args: argparse.Namespace, run_dir: Path) -> list[str]:
    """出：detach 子进程的 resume 子命令 argv（不含程序名前缀）。

    ``--detach`` 剥离；其余旗标原样转递（unblock／accept-artifact 等语义
    属子进程，父侧不解读）。
    """
    argv = ["tuner", "resume", str(run_dir.resolve()), "--max-ticks", str(args.max_ticks)]
    if args.unblock:
        argv.append("--unblock")
    for rel in args.accept_artifact or []:
        argv += ["--accept-artifact", rel]
    if args.auto_agent:
        argv.append("--auto-agent")
    for flag, value in (
        ("--agent-max-turns", args.agent_max_turns),
        ("--agent-run-test-budget", args.agent_run_test_budget),
        ("--agent-approval", args.agent_approval),
    ):
        if value is not None:
            argv += [flag, str(value)]
    return argv


def _detach(args: argparse.Namespace, run_dir: Path, child_argv: list[str]) -> int:
    """转投后台子进程并立即返回（人读或 ``--json``）。出：退出码。"""
    info = process.spawn_detached(child_argv, run_dir=run_dir)
    payload = {
        "spawned": True,
        "run_dir": str(run_dir),
        "pid": info.pid,
        "log_path": str(info.log_path),
        "started_at": info.started_at,
        "argv": list(info.argv),
        "next_steps": [
            f"msagent tuner status {run_dir}",
            f"msagent tuner events {run_dir} --since <last_seq> --limit 50",
        ],
    }
    if getattr(args, "as_json", False):
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    console.print_success(f"已转投后台（pid {info.pid}）——日志：{info.log_path}")
    console.print(f"看进度：msagent tuner status {run_dir}")
    console.print(f"看事件：msagent tuner events {run_dir} --since <last_seq>")
    return 0


def _outcome_payload(outcome: RunOutcome, run_dir: Path) -> dict[str, Any]:
    """出：run/resume 前台循环结果的机器可读形态（``--json`` 出口）。"""
    payload: dict[str, Any] = {
        "run_dir": str(run_dir),
        "phase": outcome.phase,
        "round_no": outcome.round_no,
        "ticks": outcome.ticks,
        "stop_reason": outcome.stop_reason,
        "detail": outcome.detail,
    }
    if outcome.handoff_phase is not None:
        payload["handoff_phase"] = outcome.handoff_phase
    if outcome.blocked_reason is not None:
        payload["blocked_reason"] = outcome.blocked_reason
    return payload


def _dry_run(coordinator: Coordinator) -> int:
    """入：``coordinator`` 协调器。出：退出码。

    只规划不执行：打印当前阶段将派发的首步任务及其参数，用于确认编排顺序与参数
    是否符合预期，不触碰服务与卡。
    """
    from msagent.tuner_orchestrator.phases import handlers

    phase = coordinator.machine.phase
    inputs = coordinator._freeze(phase, coordinator.machine.round_no)  # noqa: SLF001
    context = handlers.PlanContext(
        coordinator.store,
        phase=phase,
        round_no=coordinator.machine.round_no,
        inputs=inputs,
        resolved=coordinator._load_resolved(),  # noqa: SLF001
        params=coordinator.params,
        # 预览与实跑同一套门计数口径：重试门只数这份代码判定的成功
        code_since=str(coordinator._code.get("since") or ""),  # noqa: SLF001
    )
    tasks = handlers.plan_tasks(context)
    console.print(f"当前阶段：{phase}（第 {coordinator.machine.round_no} 轮）")
    if not tasks:
        decision = decide_next_phase(inputs)
        if decision is None:
            console.print_warning("无任务可派，且出口条件未满足——门禁输入可能缺失")
        else:
            console.print(
                f"无任务可派，出口判定：→ {decision.target}（{decision.reason}）"
            )
        return 0
    for task in tasks:
        console.print(f"将派发：{task.kind}  资源={task.requires_resources or '无'}")
        console.print(
            f"  参数：{json.dumps(task.params, ensure_ascii=False, default=str)}"
        )
    return 0


def _report_outcome(outcome: RunOutcome, run_dir: Path) -> None:
    """入：``outcome`` 循环结果、``run_dir`` run 目录。出：无（打印结论与后续动作）。"""
    text = STOP_REASON_TEXT.get(outcome.stop_reason, outcome.stop_reason)
    line = (
        f"{outcome.phase}（第 {outcome.round_no} 轮，{outcome.ticks} 个 tick）：{text}"
    )
    if outcome.stop_reason == "closed":
        console.print_success(line)
    elif outcome.stop_reason in ("handoff", "paused"):
        console.print_warning(line)
    else:
        console.print_error(line)
    if outcome.detail:
        console.print(f"  {outcome.detail}")

    if outcome.stop_reason == "handoff":
        console.print(
            f"\n交接 {outcome.handoff_phase} 给 AI 会话；产物落回 {run_dir} 后执行：\n"
            f"  msagent tuner resume {run_dir}"
        )
    elif outcome.stop_reason == "paused":
        console.print(f"\n停泊可续跑：\n  msagent tuner resume {run_dir}")
    elif outcome.stop_reason == "blocked":
        if outcome.blocked_reason == "BLOCKED_ENV":
            console.print(
                f"\n环境不可比停泊：理好现场、回退本轮补丁后两侧同窗重测：\n"
                f"  msagent tuner retest {run_dir}\n"
                f"  msagent tuner resume {run_dir}"
            )
        else:
            console.print(
                f"\n排除阻塞原因后可继续：\n  msagent tuner resume {run_dir} --unblock"
            )


# ---------------------------------------------------------------- status


def _status(args: argparse.Namespace) -> int:
    """显示 run 当前状态。

    入：``args`` status 子命令参数。出：退出码（run 不存在返回 1）。
    """
    run_dir = Path(args.run_dir)
    store = _open_store(run_dir)
    if store is None:
        return 1
    try:
        payload = status_payload(store)
        if payload is None:
            console.print_error(f"{run_dir} 下没有 run 记录")
            return 1
        if args.as_json:
            console.print(json.dumps(payload, ensure_ascii=False, indent=2))
            return 0
        _print_status(payload, store)
        return 0
    finally:
        store.close()


def status_payload(store: StateStore) -> dict[str, Any] | None:
    """入：已打开的 ``store``。出：状态摘要字典；无 run 记录返回 None。

    CLI 的 ``status`` 是这份投影的人读出口（监控壳 /tuner 的状态查询职能
    教的也是它；深挖取证另有 DB 直读）。曾与 facade 工具 ``tuner_status``
    共用——"run 现在怎么样"两个出口各写一份迟早漂移，facade 随 SB1-5 退役
    后单出口。
    """
    run = store.get_run()
    if run is None:
        return None
    return {
        "run_id": run["run_id"],
        "model": run.get("model"),
        "phase": run.get("current_phase"),
        "round_no": run.get("round_no"),
        "stop_reason": run.get("stop_reason"),
        "tasks": {
            state: len(store.tasks_by_state(state))
            for state in (
                "queued",
                "running",
                "succeeded",
                "failed",
                "cancelled",
                "invalidated",
            )
        },
        "pending_approvals": [a["approval_id"] for a in store.pending_approvals()],
        "phase_history": [
            {"phase": h["phase"], "exit_reason": h.get("exit_reason")}
            for h in store.phase_history()
        ],
    }


def _print_status(payload: dict[str, Any], store: StateStore) -> None:
    """入：``payload`` 状态摘要、``store`` 控制态。出：无（按人读格式打印）。"""
    console.print(f"run：{payload['run_id']}（模型 {payload['model'] or '未记录'}）")
    console.print(f"阶段：{payload['phase']}  第 {payload['round_no']} 轮")
    if payload["stop_reason"]:
        console.print(
            f"停止原因：{payload['stop_reason']}"
            f"（{STOP_REASON_TEXT.get(payload['stop_reason'], '')}）"
        )
    tasks = payload["tasks"]
    console.print(
        "任务："
        + "、".join(f"{state} {count}" for state, count in tasks.items() if count)
        or "任务：无"
    )
    if payload["pending_approvals"]:
        console.print_warning(f"待决审批：{'、'.join(payload['pending_approvals'])}")

    failed = store.tasks_by_state("failed")
    if failed:
        console.print("\n最近失败：")
        for row in failed[-5:]:
            console.print(
                f"  {row['task_id']}  {row['kind']}  {row.get('error') or ''}"
            )


# ---------------------------------------------------------------- approve


def _approve(args: argparse.Namespace) -> int:
    """对待决审批作出决定。

    人面审批的回填入口：监控壳 /tuner 把 pending_approvals 原样呈给人，
    人给出决定后经本命令落账。曾是 facade ``tuner_approve`` 的人侧孪生
    （facade 随 SB1-5 退役）。

    入：``args`` approve 子命令参数。出：退出码（不在待决清单返回 1）。
    """
    run_dir = Path(args.run_dir)
    store = _open_store(run_dir)
    if store is None:
        return 1
    try:
        pending = {a["approval_id"]: a for a in store.pending_approvals()}
        if args.approval_id not in pending:
            if args.as_json:
                print(
                    json.dumps(
                        {
                            "error": f"{args.approval_id} 不在待决清单（已判定或不存在）",
                            "pending": list(pending),
                        },
                        ensure_ascii=False,
                    )
                )
            else:
                current = "、".join(pending) or "无"
                console.print_error(
                    f"{args.approval_id} 不在待决清单（已判定或不存在）；当前待决：{current}"
                )
            return 1
        store.decide_approval(args.approval_id, args.decision, by="user")
        remaining = [a["approval_id"] for a in store.pending_approvals()]
        if args.as_json:
            print(
                json.dumps(
                    {
                        "approval_id": args.approval_id,
                        "decision": args.decision,
                        "remaining": remaining,
                    },
                    ensure_ascii=False,
                )
            )
        else:
            console.print_success(
                f"{args.approval_id} → {args.decision}"
                + (f"；剩余待决：{'、'.join(remaining)}" if remaining else "；待决已清空")
            )
        return 0
    finally:
        store.close()


# ---------------------------------------------------------------- pause / stop


def _pause(args: argparse.Namespace) -> int:
    """请求协作式暂停：控制文件 + tick 边界生效（run 进程须在跑）。

    入：``args`` pause 子命令参数。出：退出码（没有在跑的进程返回 1）。

    tick 可为分钟到小时级（基线、采集、agent 调起都在 tick 内），停泊等的是
    **当前 tick 完成**——等不及的人走 ``stop``。已停的 run 不接受暂停（请求
    给的是活进程），直接 resume 续跑。
    """
    run_dir = Path(args.run_dir)
    run = _read_run(run_dir)
    if run is None:
        return 1
    if not process.run_process_alive(run_dir):
        reason = run.get("stop_reason") or "无停止记录"
        if args.as_json:
            print(
                json.dumps(
                    {"error": "没有在跑的 run 进程", "stop_reason": reason},
                    ensure_ascii=False,
                )
            )
        else:
            console.print_error(
                f"没有在跑的 run 进程（停止原因：{reason}）。暂停请求给的是活进程；"
                f"已停的 run 直接续跑：msagent tuner resume {run_dir}"
            )
        return 1
    pid = process.read_pid(run_dir) or 0
    process.request_pause(run_dir, pid)
    if args.as_json:
        print(json.dumps({"requested": True, "pid": pid}, ensure_ascii=False))
    else:
        console.print_success(
            f"已请求暂停（{process.PAUSE_REQUEST_NAME}）。在当前 tick 完成后的边界"
            "生效——tick 可为分钟到小时级；等不及用 stop 硬停。"
            f"停泊后续跑：msagent tuner resume {run_dir}"
        )
    return 0


def _stop(args: argparse.Namespace) -> int:
    """硬停机闸：立即终止 run 进程（不等 tick 边界）。

    入：``args`` stop 子命令参数。出：退出码（没有在跑的进程返回 1）。

    detached 进程没有可继承的终端，Ctrl-C 到不了它——这是人与后续工具的唯一
    停止路。硬停可能截断正在执行的任务；善后（死任务、超时租约、孤儿服务）由
    下次 resume 的校准环节处理，不假装优雅。
    """
    run_dir = Path(args.run_dir)
    run = _read_run(run_dir)
    if run is None:
        return 1
    if not process.run_process_alive(run_dir):
        reason = run.get("stop_reason") or "无停止记录"
        if args.as_json:
            print(
                json.dumps(
                    {"error": "没有在跑的 run 进程", "stop_reason": reason},
                    ensure_ascii=False,
                )
            )
        else:
            console.print_error(
                f"没有在跑的 run 进程（停止原因：{reason}）——无事可停"
            )
        return 1
    pid = process.read_pid(run_dir) or 0
    stopped = process.terminate_run(run_dir, grace_seconds=args.grace)
    if args.as_json:
        print(
            json.dumps(
                {
                    "terminated": bool(stopped),
                    "pid": pid,
                    "grace_seconds": args.grace,
                },
                ensure_ascii=False,
            )
        )
        return 0 if stopped else 1
    if not stopped:
        console.print_error(
            "未能确认进程已退出（pid 可能已被复用或权限不足）——"
            "先核对 run.pid 与系统进程再处置"
        )
        return 1
    console.print_warning(
        "run 进程已终止。硬停不等 tick 边界：正在执行的任务可能被截断，其善后"
        "（死任务、超时租约、孤儿服务）由下次 resume 的校准环节处理。"
        f"续跑：msagent tuner resume {run_dir}"
    )
    return 0


def _read_run(run_dir: Path) -> dict[str, Any] | None:
    """入：``run_dir`` run 目录。出：runs 表记录；目录/控制态/run 记录缺失时为 None。

    pause/stop 都要它：既验"这是个 run 目录"，又要 run 的 stop_reason 做
    诚实报错（"没有在跑的进程"时说清它上次是怎么停的）。
    """
    store = _open_store(run_dir)
    if store is None:
        return None
    try:
        run = store.get_run()
        if run is None:
            console.print_error(f"{run_dir} 下没有 run 记录")
        return run
    finally:
        store.close()


# ---------------------------------------------------------------- retire


def _retire(args: argparse.Namespace) -> int:
    """退役清理：按 run 记过的账收走树上的改动与包内构建产物。

    入：``args`` retire 子命令参数。出：退出码（树面全部收口且产物面无
    未竟动作为 0；有账外跳过、回退未成或删失败为 1——那是需要人裁决的
    现场，报 0 会把「没清干净」混进「清完了」）。

    面向的是**已停**的 run（进程还活着先 stop）：退役 run 的账内改动（csrc
    编辑、包内重编产物）会跨 run 遗留在共享树上，把下一个 run 堵死在净树
    门外（#57 真机实锤）。机器只撤销 run 自己记过账的改动，账外一律不动、
    只报告；产物面缺省只盘点，``--purge`` 才删。
    """
    run_dir = Path(args.run_dir)
    store = _open_store(run_dir)
    if store is None:
        return 1
    try:
        run = store.get_run()
        if run is None:
            console.print_error(f"{run_dir} 下没有 run 记录，无法退役清理")
            return 1
        if process.run_process_alive(run_dir):
            reason = run.get("stop_reason") or "无停止记录（还在跑）"
            console.print_error(
                f"run 进程还在跑（停止原因：{reason}）。退役清理面对的是已停的"
                f" run——先停再清：msagent tuner stop {run_dir}"
            )
            return 1
        report = retire_mod.retire_run(
            store,
            run_dir,
            purge=args.purge,
            provenance_roots=args.provenance_root,
        )
        trees_ok = all(
            row["action"] in ("reverted", "clean") for row in report["trees"]
        )
        artifacts_ok = not any(
            row["verdict"] in ("unreadable", "delete_failed")
            for row in report["artifacts"]
        )
        if args.as_json:
            print(
                json.dumps(
                    {
                        **report,
                        "trees_ok": trees_ok,
                        "artifacts_ok": artifacts_ok,
                    },
                    ensure_ascii=False,
                    default=str,
                )
            )
        else:
            _print_retire_report(report)
        return 0 if trees_ok and artifacts_ok else 1
    finally:
        store.close()


def _print_retire_report(report: dict[str, Any]) -> None:
    """入：``retire_run`` 的报告。出：无（逐面打印；账外与归属不明逐条点名）。"""
    labels = {
        "reverted": "已按记录回退",
        "clean": "树上已净",
        "skipped_foreign": "跳过——账外已跟踪改动在场",
        "skipped": "跳过——探不出可机器撤销的树",
        "failed": "回退未成",
    }
    console.print("树面：")
    if not report["trees"]:
        console.print("  无可清项（本 run 没在任何树上记过账）")
    for row in report["trees"]:
        line = f"  - {row['tree']}：{labels[row['action']]}"
        if row.get("detail"):
            line += f"（{row['detail']}）"
        console.print(line)
        for name in row.get("foreign") or []:
            console.print(f"      账外未动：{name}")
    rows = report["artifacts"]
    if rows or report["run_scoped"] or report["stray"]:
        console.print("产物面（csrc 链包内构建产物按 stamp 记账）：")
        purged = [r["path"] for r in rows if r["verdict"] == "purged"]
        candidates = [r["path"] for r in rows if r["verdict"] == "candidate"]
        spared = [r["path"] for r in rows if r["verdict"] == "spared"]
        gone = [r["path"] for r in rows if r["verdict"] == "gone"]
        broken = [r for r in rows if r["verdict"] in ("unreadable", "delete_failed")]
        if purged:
            console.print(f"  已删除 {len(purged)} 项：{'、'.join(purged)}")
        if candidates:
            console.print(
                f"  可清理 {len(candidates)} 项（加 --purge 删除）："
                f"{'、'.join(candidates)}"
            )
        if spared:
            console.print(
                f"  已被后续构建覆盖、未动 {len(spared)} 项：{'、'.join(spared)}"
            )
        if gone:
            console.print(f"  已不在 {len(gone)} 项")
        for row in broken:
            console.print(f"  {row['verdict']}：{row['path']}（{row['detail']}）")
        if report["run_scoped"]:
            console.print(
                f"  隔离安装 stamp {len(report['run_scoped'])} 个"
                "（产物随 run 目录留档，不占树、不删）"
            )
        for item in report["stray"]:
            console.print(f"  归属不明、只报告：{item}")
    else:
        console.print("产物面：无可清项（没有 stamp 记账）")
    for row in report.get("beyond_account") or []:
        console.print(
            f"产物目录账外面（{row['dir']}，共 {len(row['beyond_account'])} 件"
            "——机器不删，删除前先验出生）："
        )
        shown = 0
        for path, verdict in row["provenance"].items():
            if shown >= 20:
                console.print(
                    f"      ……等 {len(row['beyond_account']) - shown} 件"
                )
                break
            shown += 1
            rel = str(Path(path).relative_to(row["dir"]))
            if verdict["status"] == "standard_suspect":
                console.print(
                    f"      {rel}：对照在位（{'、'.join(verdict['hits'])}）＝"
                    "出厂标配嫌疑、勿删"
                )
            else:
                console.print(
                    f"      {rel}：来历不明（未配对照根或对照无此件）——"
                    "删前人工定谳（整目录 rm -rf 禁用：170606 事故曾以此断标配）"
                )
    console.print(f"run_retired 事件已落（seq {report['event_seq']}）。")


# ---------------------------------------------------------------- events


def _events(args: argparse.Namespace) -> int:
    """读事件流；``--follow`` 时尾随 jsonl 持续输出新增事件。

    入：``args`` events 子命令参数。出：退出码（run 目录不存在返回 1）。

    历史（非 follow）从 SQLite 读：可索引、可过滤、run 进程持有写句柄时读并发
    安全；follow 尾随的是 ``events/events.jsonl``——store 的事件双写里 jsonl
    就是"可移交/可 follow"的那一路，纯追加语义天然可 tail，且不长期占住任何
    数据库句柄。
    """
    run_dir = Path(args.run_dir)
    if args.follow:
        return _events_follow(run_dir, args)

    store = _open_store(run_dir)
    if store is None:
        return 1
    try:
        rows = store.events(
            since_seq=args.since_seq, event_type=args.event_type, limit=args.limit
        )
        for row in rows:
            _print_event(row, as_json=args.as_json)
        if not rows:
            hint = (
                f"（过滤条件：type={args.event_type}，since>{args.since_seq}）"
                if args.event_type or args.since_seq
                else ""
            )
            console.print_warning(f"没有匹配的事件{hint}")
        return 0
    finally:
        store.close()


def _print_event(row: dict[str, Any], *, as_json: bool) -> None:
    """入：``row`` 事件行（store.events 或 jsonl 解析结果，同构）。出：无。

    经 ``print`` 而非 console：payload 是 JSON，方括号会被富文本当标记解析、
    折行也会污染机器可读性——同一理由 ``--json`` 输出从来都走 print。
    """
    if as_json:
        print(json.dumps(row, ensure_ascii=False, default=str))
        return
    loc = f"{row['phase']}#{row['round_no']}" if row.get("phase") else ""
    payload = json.dumps(row["payload"], ensure_ascii=False, default=str)
    print(f"#{row['seq']}  {row['ts']}  {row['type']}  {loc}  {payload}".rstrip())


def _events_follow(run_dir: Path, args: argparse.Namespace) -> int:
    """follow 模式：打印已有事件后尾随 jsonl 新增，Ctrl-C 干净退出。

    run 目录校验与其他只读命令同一口径（不静默新建、不给错目录陪跑）；但
    ``events.jsonl`` 本身不要求已存在——刚起跑的 run 还没写第一条事件，follow
    的意义恰是等它出现。
    """
    store = _open_store(run_dir)
    if store is None:
        return 1
    events_path = store.events_path
    store.close()

    console.print(f"尾随 {events_path}（Ctrl-C 退出）")
    try:
        for row in _tail_jsonl(events_path, since_seq=args.since_seq,
                               event_type=args.event_type):
            _print_event(row, as_json=args.as_json)
    except KeyboardInterrupt:
        return 0
    return 0


def _tail_jsonl(
    path: Path, *, since_seq: int = 0, event_type: str | None = None
) -> Iterator[dict[str, Any]]:
    """尾随 jsonl 事件文件：先吐已有行，再轮询新增。

    入：``path`` 事件文件、``since_seq`` 只产出序号大于它的行、``event_type``
    只产出该类型。出：逐行产出解析后的事件字典（与 ``store.events`` 的行同构）。

    永不自行结束——结束是调用方的事（CLI 靠 Ctrl-C，测试里关掉生成器）。
    半行容错：写进程可能写到一半（行未带换行符），此时不产出、偏移不推进，
    下一轮从行首重读；解析失败但完整的行跳过——它不是"还没写完"，是坏了。
    """
    offset = 0
    while True:
        if path.is_file():
            with path.open("rb") as handle:
                handle.seek(offset)
                chunk = handle.read()
            lines = chunk.split(b"\n")
            # 两种情形都去掉末段再消费：完整文件（带尾换行）的末段是 split
            # 产生的空串，半行的末段是写了一半的内容——把空串算进偏移会
            # 越过文件末尾 1 字节，追加的新行就从中间读起、解析失败被丢弃
            complete = lines[:-1]
            offset += sum(len(raw) + 1 for raw in complete)
            for raw in complete:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if since_seq and int(data.get("seq") or 0) <= since_seq:
                    continue
                if event_type and data.get("type") != event_type:
                    continue
                yield data
        time.sleep(0.5)


# ---------------------------------------------------------------- report


def _follow_should_stop_observing(frame: Any, child: Any) -> bool:
    """出：follow 轮询循环该不该收尾。

    子进程已退场（自起模式）＝收尾；``frame.stopped`` 为真终态（非
    ``"blocked"``）＝收尾——blocked 是停泊而非终局（``resume --unblock``
    续跑同一 run），不该让 observe-only 在这里静默退出（B25）。
    """
    if child is not None and child.poll() is not None:
        return True
    return bool(frame.stopped) and frame.stopped != "blocked"


def _follow(args: argparse.Namespace) -> int:
    """live 终端视图：同终端实时渲染 run 进度（相位/baseline 读数/profiling/
    kernel agent 内环工作流/决策路由）。

    两种模式：``--observe-only``＝纯观察既有 run（Ctrl-C 只退观察、不碰 run）；
    缺省＝自起模式——经 ``python run.py`` 同解释器拉起 ``tuner run`` 子进程
    （前台形态），Ctrl-C 转发 SIGTERM 给子进程（run 走停泊语义——前台形态
    不落 run.pid、stop 动词够不着，信号转发是唯一干净收尾）。

    渲染面细节见 ``monitor_render.py``；解析层（事件尾随/产物探测）见
    ``monitor.py``——本函数只做进程生命周期与刷新循环。
    """
    import signal
    import subprocess
    import sys

    from msagent.tuner_orchestrator.monitor import RunMonitor
    from msagent.tuner_orchestrator.monitor_render import live, snapshot_renderable

    run_dir = Path(args.run_dir)
    # REMAINDER 会把 run_dir 之后的旗标全数吞进 run_args（含本命令自己的
    # --observe-only——写在 run_dir 后即被吞、observe 恒 False），观察态以
    # run_args 内检为准兜底；透传面以「-- 分隔」为约定（见 follow parser help）
    observe_only = bool(args.observe_only) or "--observe-only" in (args.run_args or [])
    if observe_only:
        args.run_args = []
    child: subprocess.Popen | None = None
    if not observe_only:
        script = _launcher_root() / "run.py"
        argv = (
            [sys.executable, str(script), "tuner", "run", *args.run_args]
            if script.is_file()
            else [sys.executable, "-m", "msagent.cli.bootstrap.app", "tuner", "run", *args.run_args]
        )
        child = subprocess.Popen(argv, cwd=_launcher_root())

    monitor = RunMonitor(run_dir)
    out_console, view = live()
    stopping = False

    def _forward(_sig, _frame) -> None:  # noqa: ANN001 - 信号处理器签名
        nonlocal stopping
        stopping = True

    try:
        signal.signal(signal.SIGINT, _forward)
        with view:
            while not stopping:
                frame = monitor.poll()
                view.update(
                    snapshot_renderable(frame, console=out_console)
                )
                if _follow_should_stop_observing(frame, child):
                    break
                time.sleep(0.5)
            if stopping and child is not None and child.poll() is None:
                child.send_signal(signal.SIGTERM)
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    child.kill()
    except KeyboardInterrupt:
        if child is not None and child.poll() is None:
            child.send_signal(signal.SIGTERM)
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill()
    finally:
        if child is not None and child.poll() is None:
            child.kill()
    return 0


def _launcher_root() -> Path:
    """出：run.py 薄壳所在的仓根（源码树面）。"""
    return Path(__file__).resolve().parents[2]


def _report(args: argparse.Namespace) -> int:
    """打印 run 已产出的人读报告：终报优先，否则最新一轮的投射报告。

    入：``args`` report 子命令参数。出：退出码（无任何报告产物返回 1——
    与 status 对"没有 run 记录"的口径一致：没产物不是错误操作，但结果上
    没有可报的东西）。
    """
    run_dir = Path(args.run_dir)
    store = _open_store(run_dir)
    if store is None:
        return 1
    try:
        run = store.get_run()
        if run is None:
            console.print_error(f"{run_dir} 下没有 run 记录")
            return 1
    finally:
        store.close()

    rounds = _available_round_reports(run_dir)
    final = run_dir / "final_report.md"

    if args.round_no is not None:
        chosen = run_dir / f"round-{args.round_no}" / "projection_report.md"
        if not chosen.is_file():
            available = "、".join(f"第 {r.parent.name.removeprefix('round-')} 轮"
                                  for r in rounds) or "无"
            console.print_error(
                f"第 {args.round_no} 轮没有投射报告；有投射报告的轮：{available}"
            )
            return 1
    elif final.is_file():
        chosen = final
    elif rounds:
        chosen = rounds[-1]
    else:
        console.print_error(
            "还没有任何报告产物。投射报告在每轮 E2E_VALIDATE 阶段生成"
            f"（round-N/projection_report.md），终报在收口时生成（final_report.md）。"
            f"当前：{run.get('current_phase')} 第 {run.get('round_no')} 轮"
        )
        return 1

    text = chosen.read_text(encoding="utf-8", errors="replace")
    if args.as_json:
        print(json.dumps({"path": str(chosen), "content": text}, ensure_ascii=False))
        return 0

    # 清单先行：让人知道还有什么可看，再进正文
    console.print(
        f"终报：{'有' if final.is_file() else '无'}；"
        f"有投射报告的轮：{'、'.join(r.parent.name.removeprefix('round-') for r in rounds) or '无'}"
    )
    console.print(f"报告：{chosen}")
    # 正文经 print：报告是 markdown 原文，任何渲染装饰都会污染它（同 handoff-prompt）
    print(text, end="" if text.endswith("\n") else "\n")
    return 0


def _available_round_reports(run_dir: Path) -> list[Path]:
    """出：有投射报告的轮目录列表，按**轮号数值序**排列。

    字典序会把 round-10 排在 round-2 前面——"最新一轮"就选错了。
    """
    out = []
    for d in run_dir.glob("round-*"):
        if (d / "projection_report.md").is_file():
            try:
                no = int(d.name.removeprefix("round-"))
            except ValueError:
                continue
            out.append((no, d / "projection_report.md"))
    return [p for _, p in sorted(out, key=lambda pair: pair[0])]


# ---------------------------------------------------------------- resume


def _resume(args: argparse.Namespace) -> int:
    """从控制态恢复后继续驱动循环。

    入：``args`` resume 子命令参数。出：退出码。

    恢复前由协调器的校准环节清理残留（死任务、过期租约、孤儿服务）。``--unblock``
    用于已排除阻塞原因后解除阻塞态，回到被阻塞的阶段继续，而非从头开始。解除
    同时是失败账分界点（``run_unblocked`` 事件）：熔断计数自解除时刻重起——
    旧失败不压在人工断言已变的新条件头上；同量具两连败会先开窗停派、把修法
    递给 agent 会话，修不好烧满新账才再熔断。
    """
    run_dir = Path(args.run_dir)
    store = _open_store(run_dir)
    if store is None:
        return 1
    run = store.get_run()
    if run is None:
        console.print_error(f"{run_dir} 下没有 run 记录，无法恢复")
        store.close()
        return 1
    # detach：起跑前探活——活进程在场即拒（两个驱动写同一控制态＝双派发
    # 风险）；探活过后转投子进程，父侧即返回。子进程跑现行前台路径零改
    if args.detach:
        if process.run_process_alive(run_dir):
            reason = run.get("stop_reason") or "无停止记录"
            console.print_error(
                f"活进程在场（{process.read_pid(run_dir)}；停止原因栏：{reason}）。"
                "双驱动写同一控制态有双派发风险——先 stop 或等其结束再 resume --detach"
            )
            store.close()
            return 1
        store.close()
        return _detach(args, run_dir, _resume_child_argv(args, run_dir))
    params = {**_params_from_run(run), **_agent_params(args, run_dir)}
    store.close()
    # 老目录补装/内容刷新（幂等）：run 目录里的人面会话要能 /tuner
    sc.materialize_monitor_skill(run_dir)

    coordinator = Coordinator(run_dir, run["run_id"], params=params)
    try:
        if args.accept_artifact:
            for row in coordinator.accept_artifacts(args.accept_artifact):
                if row.get("error"):
                    console.print_error(f"  {row['path']}：{row['error']}")
                elif row["old"] == row["new"]:
                    console.print(f"  {row['path']}：内容与登记一致，无需接受")
                else:
                    console.print(
                        f"  已接受 {row['path']}：{row['old'][:12]}… → {row['new'][:12]}…"
                    )
        if coordinator.machine.is_blocked:
            if not args.unblock:
                console.print_error(
                    f"run 处于阻塞态（{coordinator.machine.state.blocked_reason}）。"
                    "排除原因后加 --unblock 继续"
                )
                return 1
            # 解除走 coordinator.unblock：还原后立即落盘。此前直调
            # machine.unblock 只改内存态，而阶段落盘只挂在 _apply_decision
            # 的 advance 之后——顶层停在 OPERATOR_TUNING 的 run 可以整天没有
            # 新的顶层迁移，phase.json 与 runs 表双双冻结在进 BLOCKED 的
            # 那一刻，每次 resume 都读到 BLOCKED 都得再 --unblock（真机 27B
            # 粘性实证：115 的 resume 脚本恰好焊死了 --unblock 才没停摆）
            coordinator.unblock(detail="命令行解除")
            console.print_warning(f"已解除阻塞，回到 {coordinator.machine.phase}")
        elif args.unblock and (coordinator.store.get_run() or {}).get("stop_reason") == "blocked":
            # 熔断类停止（kind 失败上限，_dispatch_planned 的 stop 路径）不进
            # 机器 BLOCKED，只记 run 级 stop_reason——此前 --unblock 在这层被
            # 整体忽略（旗标只在 machine.is_blocked 分支里被读）。真机 r11 实锤
            # 即此形：resume --unblock 发车，失败计数却跨解除累计 3→4，首个
            # 重试当场再熔断。--unblock 在这层同样是「人工断言已排除」，走同一
            # 个 coordinator.unblock：清 run 停止原因＋落 run_unblocked 分界点
            # （失败账自此刻重起，见 _repeated_failures）
            coordinator.unblock(detail="命令行解除")
            console.print_warning("已按解除续跑：失败计数自此刻重起")
        if not getattr(args, "as_json", False):
            console.print(
                f"从 {coordinator.machine.phase}（第 {coordinator.machine.round_no} 轮）继续"
            )
        # 预算窗与 run 对称（真机 27B 两连死实证）：resume 此前调 run() 不带
        # deadline——预算只在 run 子命令接了线（_run 里 monotonic()+budget*60），
        # resume 起的车一毫秒预算都没有。两层后果：tick 循环不查预算只是慢；
        # 而 agent 调起 deadline=None 时子进程不限时（runner.py 的 _run_claude），
        # claude 挂死即永久挂死——零事件、零日志、无 traceback，杀进程是唯一
        # 出路。预算值取 runs 表登记的 budget_minutes（_params_from_run 已带回
        # params）：单进程会话窗语义与 run 一致；存量 run 没登记过预算时不凭空
        # 造（deadline=None 维持旧行为——没说过预算的 run 不替它定）
        budget = params.get("budget_minutes")
        deadline = (
            time.monotonic() + float(budget) * 60 if budget is not None else None
        )
        outcome = coordinator.run(max_ticks=args.max_ticks, deadline=deadline)
        if getattr(args, "as_json", False):
            print(json.dumps(_outcome_payload(outcome, run_dir), ensure_ascii=False))
        else:
            _report_outcome(outcome, run_dir)
        return 0 if outcome.stop_reason in ("closed", "handoff", "paused") else 1
    finally:
        coordinator.close()


def _params_from_run(run: dict[str, Any]) -> dict[str, Any]:
    """入：``run`` runs 表记录。出：恢复用的 run 级参数。

    意图从库中取回，使恢复后的判定与首次运行用同一组口径；未记录的项留空，由
    阶段处理器按默认值处理。
    """
    intent: dict[str, Any] = {}
    raw = run.get("intent_json")
    if raw:
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                intent = parsed
        except json.JSONDecodeError:
            intent = {}
    goal = intent.get("goal") or {}
    params = {"model": run.get("model"), "intent": intent, **_expand_intent(intent)}
    # 预算以 runs 表为准：它是 run 创建时登记的权威值
    if run.get("budget_minutes") is not None:
        params["budget_minutes"] = run["budget_minutes"]
    if not params.get("target_gain_pct"):
        params["target_gain_pct"] = goal.get("target_gain_pct")
    return params


# ---------------------------------------------------------------- retest


def _retest(args: argparse.Namespace) -> int:
    """BLOCKED_ENV 停泊的两侧同窗重测：作废两侧记录，路由回 BASELINE。

    入：``args`` retest 子命令参数。出：退出码。
    重测本身不跑测量——它只清出重测的通路（作废记录、退役重贴产物、路由），
    实际重走由 ``resume`` 驱动。拒绝时把处置方向一并打印（哪个停泊原因该走
    哪条路），不让人对着退出码猜。
    """
    run_dir = Path(args.run_dir)
    store = _open_store(run_dir)
    if store is None:
        return 1
    run = store.get_run()
    if run is None:
        console.print_error(f"{run_dir} 下没有 run 记录，无法重测")
        store.close()
        return 1
    params = _params_from_run(run)
    store.close()

    coordinator = Coordinator(run_dir, run["run_id"], params=params)
    try:
        report = coordinator.retest()
        if not report.get("ok"):
            if args.as_json:
                print(json.dumps(report, ensure_ascii=False))
            else:
                console.print_error(f"拒绝重测：{report.get('reason')}")
                console.print(f"  处置：{report.get('hint')}")
            return 1
        if args.as_json:
            print(json.dumps(report, ensure_ascii=False))
            return 0
        console.print(
            f"已作废 {len(report['invalidated'])} 条测量/判定记录"
            f"（基线侧 {report['baseline_count']}、"
            f"round-{report['round_no']} 侧 {report['round_count']}）"
        )
        for rel in report["retired"]:
            console.print(f"  退役产物：{rel} → state/retest-retired/")
        if report["baseline_retired"]:
            console.print(
                f"已退役基线侧判据件 {len(report['baseline_retired'])} 件"
                "（baseline.json / e2e/perf / e2e/accuracy 门面）"
                " → state/retest-retired/baseline/"
            )
        console.print(
            f"已路由回 {report['routed_to']}"
            f"（第 {report['round_no']} 轮起重走同一改动）"
        )
        console.print_warning(
            "ops 前置（两段时序，retest 不代劳）：retest 前物理树须已回退本轮改动"
            "（否则基线量的是补丁态代码）；基线测毕、重走到达 REDEPLOY 前须把补丁"
            "重贴回树（执行器只重编＋重启，要求改动已在树上）"
        )
        console.print(f"下一步：msagent tuner resume {run_dir}")
        return 0
    finally:
        coordinator.close()


# ---------------------------------------------------------------- replay


def _replay(args: argparse.Namespace) -> int:
    """用历史判定输入重算每次迁移并比对结论。

    入：``args`` replay 子命令参数。出：退出码（存在不一致返回 1）。

    事件中记录了每次迁移当时的判定输入，重新喂给纯函数即可复算。结论不一致说明
    判定逻辑在此期间已变更——这是判定可重放的用途：定位变更影响了哪些历史决策，
    而非验证当时的执行。
    """
    run_dir = Path(args.run_dir)
    store = _open_store(run_dir)
    if store is None:
        return 1
    try:
        rows = store.events(event_type="phase_decision")
        if not rows:
            console.print_warning("事件流中没有迁移记录")
            return 0

        results = []
        mismatches = 0
        for row in rows:
            payload = row["payload"]
            inputs = payload.get("predicate_inputs") or {}
            recorded_target = payload.get("to")
            recorded_reason = payload.get("reason")
            if not inputs:
                results.append(
                    {
                        "seq": row["seq"],
                        "from": payload.get("from"),
                        "to": recorded_target,
                        "status": "无判定输入，无法重算",
                    }
                )
                continue
            replayed = decide_next_phase(inputs)
            same = replayed is not None and (
                replayed.target == recorded_target
                and replayed.reason == recorded_reason
            )
            if not same:
                mismatches += 1
            results.append(
                {
                    "seq": row["seq"],
                    "from": payload.get("from"),
                    "to": recorded_target,
                    "reason": recorded_reason,
                    "replayed_to": replayed.target if replayed else None,
                    "replayed_reason": replayed.reason if replayed else None,
                    "status": "一致" if same else "不一致",
                }
            )

        if args.as_json:
            console.print(json.dumps(results, ensure_ascii=False, indent=2))
        else:
            for item in results:
                line = (
                    f"#{item['seq']}  {item.get('from')} → {item.get('to')}"
                    f"  {item['status']}"
                )
                if item["status"] == "不一致":
                    console.print_error(
                        line + f"（重算得 {item.get('replayed_to')}"
                        f" / {item.get('replayed_reason')}）"
                    )
                else:
                    console.print(line)
            total = len(results)
            if mismatches:
                console.print_error(f"\n{total} 次迁移中 {mismatches} 次重算不一致")
            else:
                console.print_success(f"\n{total} 次迁移重算全部一致")
        return 1 if mismatches else 0
    finally:
        store.close()


# ---------------------------------------------------------------- code-id


def _code_id(args: argparse.Namespace) -> int:
    """打印**当前进程实际 import 的那份代码**的身份，并可断言其中含某段文本。

    入：``args`` code-id 子命令参数。出：退出码（0 一致，1 断言未过）。

    这个命令存在的理由是一次完整白跑：规划器里那段"基准命令未提案就不派基线"的防护
    在仓库里、在位、唯一，而真机上同一个任务仍被派了四次。查了三轮才发现问题不在
    代码里——**跑着的那份不是仓库那份**（协调器进程先 import 了旧代码，安装才写完
    新文件）。

    所以：``git log`` 能告诉你"仓库里修了"，这只是必要条件。要回答"修的那份在跑吗"，
    得问 import 进来的模块。``--expect`` 把这个问句变成一条可放进脚本的断言：

    .. code-block:: bash

        msagent tuner code-id --expect 'if not plan.get("benchmark_command")'

    配套的顺序纪律是**装 → 验 → 才起进程，三步不交叠**。本命令只占第二步；把它和
    启动写进同一条 shell 调用就会退化成那次白跑的形状——后台启动立即返回，而安装
    还在写文件。
    """
    from msagent.tuner_orchestrator.state import codeid

    info = codeid.compute()
    missing: list[str] = []
    for text in args.expect or []:
        if not _installed_source_contains(text):
            missing.append(text)

    if args.as_json:
        print(
            json.dumps(
                {**info, "missing_expectations": missing},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 1 if missing else 0

    console.print(codeid.describe(info))
    for text in args.expect or []:
        mark = "✗" if text in missing else "✓"
        console.print(f"{mark} {text}")
    if missing:
        console.print_error(
            f"{len(missing)} 项断言不在装好的代码里——装的不是你以为的那份，"
            "此时起进程等于白跑"
        )
        return 1
    return 0


def _installed_source_contains(text: str) -> bool:
    """入：``text`` 待查文本。出：它是否出现在装好的 ``msagent`` 包源码里。

    读的是 ``msagent.__file__`` 推出的安装目录，而不是当前工作目录——在仓库里敲这个
    命令时两者可能不是同一份，而本命令的全部意义就在于区分它们。

    范围与 :func:`msagent.tuner_orchestrator.state.codeid.compute` 的身份同覆盖
    （整个包的 ``.py``）。曾只扫 ``tuner_orchestrator`` 子包：工具瘦身把 facade
    标记放进 ``tools/internal`` 与 ``agents`` 后它们假阴性——字符串装进包里、探针
    却报 FAIL，验证方只能 grep 手工补验，而这道门本该一道命令关死（真机首装验出）。
    """
    try:
        import msagent

        root = Path(msagent.__file__).resolve().parent
        for path in sorted(root.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            if text in path.read_text(encoding="utf-8", errors="replace"):
                return True
    except (ImportError, AttributeError, TypeError, OSError):
        return False
    return False


# ---------------------------------------------------------- handoff-prompt


def _handoff_prompt(args: argparse.Namespace) -> int:
    """打印当前阶段的交接提示词。

    入：``args`` handoff-prompt 子命令参数。出：退出码。

    **只生成文本，不调起任何 agent、不改动任何状态。** 它把控制面手里已有的事实
    （run 目录、阶段、轮号、期望产物与必填字段、选中候选、哪个负载有算子级统计、
    各轮裁决历史）投影成一段可直接粘给 AI 会话的提示词。

    此前这段提示词由人手写：真机第 20 轮那个 `errors: 0` 是部署侧把字段契约逐条
    钉进自己的首轮指令里换来的——换个人、换个 run 就得重来一遍。契约本该由控制面
    提供，因为它手里本来就有全部事实。自动调起 agent 属 P2 后续批次，此处先把
    "提示词由人发明"降为"提示词由人转交"。
    """
    run_dir = Path(args.run_dir)
    store = _open_store(run_dir)
    if store is None:
        return 1
    try:
        run = store.get_run()
        if run is None:
            console.print_error(f"{run_dir} 下没有 run 记录")
            return 1
        phase = args.phase or run.get("current_phase") or pm.INIT
        round_no = (
            args.round_no
            if args.round_no is not None
            else int(run.get("round_no") or 1)
        )
        if phase not in pm.PHASES:
            console.print_error(f"阶段 {phase!r} 不存在；可用：{'、'.join(pm.PHASES)}")
            return 2

        projection = project(run_dir, phase=phase, round_no=round_no, store=store)
        if args.as_json:
            # 与提示词正文同样走 print：富文本渲染会按终端宽度折行，而折行会插入
            # 换行符使 JSON 不可解析——机器可读的输出不该经过为人眼准备的渲染器
            print(
                json.dumps(_projection_json(projection), ensure_ascii=False, indent=2)
            )
            return 0

        # 混合通道阶段打提案式提示词，而不是交接契约。**两者不同源会误导诊断**：
        # 部署侧照这个命令的输出判断"agent 收到的是老式交接契约"，而真实调起走的是
        # render_role——结论在实质上对（任务那句话共用，确实要求手写产物），但依据
        # 不对。既然这个命令的用途是"看 AI 会看到什么"，就该打它真会看到的那份。
        #
        # 人工接管仍是合法路径（回传产物的契约没撤），故附一行说明怎么走。
        from msagent.tuner_orchestrator.phases import handlers as _handlers

        if projection.phase in _handlers.MIXED_PHASES:
            role = reg.role_for_phase(projection.phase) or "operator"
            text = render_role(projection, role)
            text += (
                "\n---\n"
                "以上是自动调起时 AI 收到的提示词（提案式）。若要人工接管本阶段，"
                f"把结论写成 {handoff.product_path(projection.phase, projection.round_no)} "
                "后执行 resume——回传契约仍然有效，字段要求用 "
                "`msagent tuner status` 看阻塞说明。\n"
            )
        else:
            text = render_handoff(projection)
        if args.out:
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text, encoding="utf-8")
            console.print_success(f"提示词已写入 {out}")
            return 0
        # 直接打印原文，不经富文本渲染：这段要被整体复制粘贴，任何装饰都会污染它
        print(text, end="")
        return 0
    finally:
        store.close()


def _projection_json(projection: Any) -> dict[str, Any]:
    """入：``projection`` 状态投影。出：可序列化字典（``--json`` 用）。

    用于排查投影本身——提示词不对时，先看是渲染的问题还是投影取错了事实。
    """
    from dataclasses import asdict

    data = asdict(projection)
    data["run_dir"] = str(projection.run_dir)
    data["missing_facts"] = projection.missing_facts
    return data


# ---------------------------------------------------------------- 内部


def _open_store(run_dir: Path) -> StateStore | None:
    """入：``run_dir`` run 目录。出：:class:`StateStore`；目录或控制态缺失时为 None。

    不创建新库：三个只读命令都要求 run 已存在，静默新建会掩盖路径写错的情形。
    """
    if not run_dir.is_dir():
        console.print_error(f"run 目录不存在：{run_dir}")
        return None
    db_path = run_dir / "state" / "coordinator.db"
    if not db_path.is_file():
        console.print_error(f"{run_dir} 下没有控制态数据库，可能不是 run 目录")
        return None
    try:
        return StateStore(run_dir, run_dir.name)
    except RuntimeError as exc:
        console.print_error(str(exc))
        return None


def phase_letters() -> dict[str, str]:
    """出：阶段到旧流程字母的对应表，供输出时与现网阶段编号对照。"""
    return dict(pm.PHASE_LETTERS)
