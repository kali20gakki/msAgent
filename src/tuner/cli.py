"""Python 启动器的 tuner 子命令：run/status/events/resume/report 等。

命令行负责参数解析、协调器构造和结果呈现；不包含优化判定逻辑。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Iterator

from tuner.bootstrap.theme import console
from tuner import process
from tuner.agents import session_config as sc
from tuner.domains.registry import BUILTIN_AGENTS
from tuner.coordinator import Coordinator, RunOutcome
from tuner.phases import model as pm
from tuner.phases.predicates import decide_next_phase
from tuner.state.store import StateStore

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
    "budget_insufficient": "预算不足（已保留基线和现场）",
    "tick_limit": "已达 tick 上限",
    "paused": "已暂停（收到暂停请求，在 tick 边界停泊）",
    "crashed": "已崩溃收口（tick 循环未捕获异常；服务已停、卡与端口已释放）",
    "stopped": "人工硬停（SIGTERM/SIGINT 落账收口；子进程已收队、服务已停、租约已放）",
}


def add_tuner_parser(subparsers: Any) -> None:
    """注册 ``tuner`` 子命令。

    入：``subparsers`` 顶层解析器的子命令集合。出：无。
    """
    parser = subparsers.add_parser(
        "tuner", help="Model-level tuning orchestration (run/status/resume/replay)"
    )
    actions = parser.add_subparsers(
        dest="tuner_action",
        metavar="{run,resume,status,events,follow,report,replay,code-id,pause,stop}",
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
        choices=("full_loop",),
        help="意图模式：完整循环",
    )
    run_parser.add_argument(
        "--ttft-limit-ms",
        type=float,
        default=None,
        help=(
            "TTFT 上限（毫秒，SLO 硬约束）；缺省不设。声明即进任务书的"
            "objective.constraints.latency_slo，候选超限＝判卷 REJECT"
        ),
    )
    run_parser.add_argument(
        "--tpot-limit-ms",
        type=float,
        default=None,
        help=(
            "TPOT 上限（毫秒，SLO 硬约束）；缺省不设。语义同 --ttft-limit-ms"
        ),
    )
    run_parser.add_argument(
        "--budget-minutes",
        type=float,
        default=None,
        help=(
            "时间预算（分钟）；缺省不设（与 skill 模式同口径：无墙钟截断，"
            "显式传值才开预算窗；新轮次模式 resume 沿用原截止时间）"
        ),
    )
    run_parser.add_argument("--total-rounds", type=int, default=None,
                            help="总业务轮数上限；默认不限，按角色权重分配，可提前收敛结束")
    run_parser.add_argument(
        "--token-budget",
        type=_parse_token_budget,
        default=None,
        help=(
            "本次 run 的 token 预算上限（input+output+thinking 累计口径）；"
            "支持单位后缀 k/m（不区分大小写，如 30k、2M、500K）；缺省不设。"
            "计量器实时统计消耗并进看板/pane；超限时停牌停泊，可改预算续跑"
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
        "--dataset", default=None, help="问答数据集引用；GPQA 基线从 aisbench.gpqa_dataset_dir 读取"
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
    run_parser.add_argument(
        "--dry-run", action="store_true", help="只规划不执行，打印将派发的首步"
    )
    # --detach 是缺省行为的显式形态（1209 死因刀后缺省即 detached），保留
    # 旗标只为旧脚本兼容；真正的开关是 --foreground（退出缺省后台）。
    run_parser.add_argument(
        "--detach",
        action="store_true",
        dest="detach",
        help=argparse.SUPPRESS,
    )
    run_parser.add_argument(
        "--foreground",
        action="store_true",
        help=(
            "前台跑：驱动进程挂在当前终端（Ctrl-C/会话拆线即死，run 仍可 "
            "resume）。缺省＝后台 detached——进程独立会话起跑，终端退出/断线"
            "不连带死驱动（1209 实锤：前台跑在 docker exec 会话里，拆线 "
            "SIGHUP 连带杀驱动且来不及落账）。预览用 --dry-run"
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
    # detach 续体标记：父进程 spawn 子进程时自带，人不用给（给了也只是跳过
    # 空目录门，不是权限面）。隐藏于 help——它是两段式起跑的内部接线，
    # 不属对外命令契约。缺省 False：父侧的空目录门与续体标记无关——
    # detached 缺省由 ``--foreground`` 缺席驱动（_run/_resume 读它分流），
    # 而空目录门只在「新建 run 真走到父侧」时判，dry-run/前台同理。
    run_parser.add_argument(
        "--detached-child",
        action="store_true",
        dest="detached_child",
        help=argparse.SUPPRESS,
    )
    run_parser.add_argument(
        "--agent-max-turns",
        type=int,
        default=None,
        help="外部 kernel agent 单次调起的轮次预算",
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
        "--agent-max-turns", type=int, default=None,
        help="外部 kernel agent 单次调起的轮次预算",
    )
    resume_parser.add_argument(
        "--token-budget",
        type=_parse_token_budget,
        default=None,
        help=(
            "修订本次 run 的 token 预算上限（支持 k/m 单位不区分大小写）；"
            "仅停泊态可改（amendments 链式记账防篡改）；剩余=新预算−已耗，"
            "修订落地后拒发自动解除，续跑继续计量"
        ),
    )
    # resume 的 --detach 是缺省行为的显式形态（1209 死因刀后缺省即
    # detached），保留旗标只为旧脚本兼容；前台回退走 --foreground。
    resume_parser.add_argument(
        "--detach",
        action="store_true",
        dest="detach",
        help=argparse.SUPPRESS,
    )
    # resume 的续体标记：与 run 侧同接线的内部旗标（隐藏于 help）——
    # 父侧 spawn 子进程时自带，子进程据此进前台驱动路径不再转投
    # （缺了它＋转投分支不排除＝resume 无限自循环，1215 实机 26 代实锤）。
    resume_parser.add_argument(
        "--detached-child",
        action="store_true",
        dest="detached_child",
        help=argparse.SUPPRESS,
    )
    resume_parser.add_argument(
        "--foreground",
        action="store_true",
        help=(
            "前台续跑：驱动进程挂在当前终端（Ctrl-C/会话拆线即死）。缺省＝"
            "后台 detached——独立会话起跑，终端退出/断线不连带杀驱动"
        ),
    )
    resume_parser.add_argument(
        "--json", action="store_true", dest="as_json", help="以 JSON 输出"
    )
    # 域 agent 跳过名单不走 resume 旗标：名单随 run 的 intent_json 落库、
    # resume 自动沿用（改名单＝对运行中 run 的干预，走手工改库流程）

    replay_parser = actions.add_parser(
        "replay", help="Recompute past transitions from events"
    )
    replay_parser.add_argument("run_dir", help="run 目录")
    replay_parser.add_argument(
        "--json", action="store_true", dest="as_json", help="以 JSON 输出"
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
            "断言这段文本出现在装好的包源码里（扫 tuner 与 domain_agents 两个"
            "顶层包，与 code_id 同覆盖）；可多次给出，有一项不在即退出码 1。"
            "用于『装完先验装进去的是什么』——验仓库不算验安装"
        ),
    )
    code_parser.add_argument(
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
        help="Live terminal view of a run (baseline/kernel agent progress)",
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
        default=40.0,
        help="POSIX 上 SIGTERM 后等编排器收口完成的宽限秒数（超时 SIGKILL）。"
        "缺省 40s＝落账＋收队 5s＋停服梯 30s 的停机预算上界——TERM 第一击"
        "即时送达、本参数只决定等多久才强杀；要快可显式传小值"
        "（Windows 对非子进程没有温和信号，直接终止）",
    )
    stop_parser.add_argument(
        "--json", action="store_true", dest="as_json", help="以 JSON 输出"
    )

async def handle_tuner_command(args: argparse.Namespace) -> int:
    """分派 ``tuner`` 的子动作。

    入：``args`` 已解析参数。出：进程退出码（0 成功，1 失败或阻塞，2 用法错误）。
    """
    action = getattr(args, "tuner_action", None)
    if action == "run":
        # 主线程直调（步 0）：事件循环在 run 期间无并发依赖——agent 调起走
        # per-call asyncio.run（domains/sdk_entry），follow/status/stop 早就是
        # 同步直调先例。主线程化的目的：signal handler 只能装在主线程，
        # 协调器的 SIGTERM/SIGINT 落账停机（graceful_stop）以此为前提。
        return _run(args)
    if action == "status":
        return _status(args)
    if action == "resume":
        return _resume(args)
    if action == "replay":
        return _replay(args)
    if action == "code-id":
        return _code_id(args)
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
    console.print_error(
        "请指定子命令：run / status / events / resume / replay /"
        " code-id / report / pause / stop"
    )
    return 2


# ---------------------------------------------------------------- run


def _run(args: argparse.Namespace) -> int:
    """新建一次 run 并驱动循环。

    入：``args`` run 子命令参数。出：退出码。
    循环为同步实现，本函数在主线程直调执行（步 0），故可直接阻塞。

    **缺省 detached**（1209 死因刀）：不带 ``--foreground`` 时驱动进程经
    ``spawn_detached``（``start_new_session=True``）独立会话起跑——终端
    退出/ssh 拆线/Ctrl-C 都不连带杀驱动（前台跑在 docker exec 会话里，
    拆线 SIGHUP 连带杀驱动且任何进程内兜底都来不及落账）。``--foreground``
    回到旧前台语义（输出直打终端、Ctrl-C 即停），供盯画面与调试。

    两段式：父侧验空→建目录→装监控壳→spawn 子进程，子进程带
    ``--detached-child`` 回到本函数把循环跑完。空目录门只在父侧判——父侧为
    了起子进程本就要往目录里写东西（监控壳、logs/、run.pid、run.proc.json），
    子进程再判一次必然看到非空而拒跑（真机 115 实锤：新建 detach run 100%
    报「目录已非空」，子进程根本进不到协调器）。
    """
    try:
        params = _build_params(args)
    except ValueError as exc:
        console.print_error(str(exc))
        return 2
    run_dir = _resolve_new_run_dir(args)
    detached_child = getattr(args, "detached_child", False)
    if not detached_child and run_dir.exists() and any(run_dir.iterdir()):
        console.print_error(
            f"run 目录已非空：{run_dir}\n"
            "若要继续此前的 run 请用 `python src/run.py tuner resume`，新建请换目录"
        )
        return 1
    run_dir.mkdir(parents=True, exist_ok=True)
    # 监控壳 skill 装进 run 目录：人面 Claude 会话（cwd＝run 目录）即见
    # /tuner；幂等 fail-soft，缺席不拦起跑
    sc.materialize_monitor_skill(run_dir)
    # 缺省（非 --foreground）且非预览：子进程跑同一条前台路径（只多一个
    # 续体标记），父侧起跑后即返回。dry-run 是预览语义（前台直接打印），
    # 不转投（v2 §5 同款理由：后台日志无人看）。续体标记排除在外——子
    # 进程就是这条路径的终点，再转投＝无限自循环（1215 实机 2840 代实锤）。
    if (
        not getattr(args, "foreground", False)
        and not args.dry_run
        and not detached_child
    ):
        return _detach(args, run_dir, _run_child_argv(args, run_dir))

    if args.agent_max_turns is not None:
        params["agent_max_turns"] = args.agent_max_turns
    # 驱动席位（刀 2.1 的 run 同款核查）：空目录门不是原子的，两个并发
    # `tuner run` 同路径可同时过门；席位锁仲裁后到者。新目录 run.pid 尚
    # 不存在，探活守卫在这里帮不上忙——锁互斥是唯一可靠的裁决面。
    seat = _acquire_driver_seat(run_dir)
    if seat is None:
        return 1
    try:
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
                # 11-25 D5：--goal 已整段下线，意图行不再打印目标收益。
                console.print(f"意图：{args.mode}，预算 {budget_text}")
            # 缺省不设预算；配置后由 coordinator 按原任务创建时间计算预算，
            # 用于分配与后续发车。到限不取消正在执行的角色。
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
    finally:
        seat.__exit__(None, None, None)


def _build_params(args: argparse.Namespace) -> dict[str, Any]:
    """入：``args`` run 子命令参数。出：协调器的 run 级参数字典。

    run 级输入（配置路径、数据集、卡号、端口、轮次上限）一律写进 ``intent`` 内层，
    再从中展开到顶层供本次进程使用。两者同源，故 ``resume`` 从控制态读回 intent 后
    能得到与首次运行完全一致的参数——若只写在顶层，这些值不会随 intent 持久化，
    恢复后会静默丢失。
    """
    total_rounds = getattr(args, "total_rounds", None)
    if total_rounds is not None:
        from domain_agents.common.round_budget import positive_int
        positive_int(total_rounds, "--total-rounds")
        if args.max_rounds is not None:
            raise ValueError("--total-rounds conflicts with --max-rounds")
    token_budget = getattr(args, "token_budget", None)
    if token_budget is not None:
        from domain_agents.common.round_budget import positive_int
        positive_int(token_budget, "--token-budget")
    intent = {
        "mode": args.mode,
        # 延迟 SLO 段（11-25 D3 改名，原 `goal` 段）：两轴上限，缺省 None＝不设。
        # 本段是 run 级延迟声明的**唯一来源**——BASELINE 相位把它原样落进
        # baseline.json 的 `latency_slo` 段，brief 装配与判卷都从那里读。
        # 吞吐目标（原 `target_gain_pct`）已随 --goal 一并下线（D5）。
        "latency_slo": {
            "ttft_limit_ms": getattr(args, "ttft_limit_ms", None),
            "tpot_limit_ms": getattr(args, "tpot_limit_ms", None),
        },
        "budget_minutes": args.budget_minutes,
        "user_goal": _latency_text(args),
        "config": args.config,
        "custom_dataset_path": args.dataset,
        "npu_devices": args.npu_devices,
        "port": args.port,
        "max_rounds": args.max_rounds,
        "total_rounds": getattr(args, "total_rounds", None),
        "token_budget": getattr(args, "token_budget", None),
        "skip_domains": _parse_skip_domains(getattr(args, "skip_domains", None)),
    }
    return {"model": args.model, "intent": intent, **_expand_intent(intent)}


def _latency_text(args: argparse.Namespace) -> str | None:
    """出：延迟 SLO 的人话一行（落 intent.user_goal，供报告/交接面直读）。

    两轴都没声明＝``None``（不写该键——「段在场但空」与「没声明」读侧同义，
    不塞空串污染声明面）。"""
    parts = [
        f"{label} ≤ {value:g}ms"
        for label, value in (
            ("TTFT", getattr(args, "ttft_limit_ms", None)),
            ("TPOT", getattr(args, "tpot_limit_ms", None)),
        )
        if value is not None
    ]
    return "，".join(parts) if parts else None


def _parse_token_budget(raw: str) -> int:
    """入：``--token-budget`` 原始值。出：token 数（int）。

    支持单位后缀（不区分大小写）：``30k``＝30,000、``2M``＝2,000,000、
    ``500K``＝500,000；纯数字照收。非正数/未知单位＝用法错误（argparse
    转 exit 2）。
    """
    text = str(raw).strip()
    scale = 1
    if text and text[-1].lower() in ("k", "m"):
        scale = 1_000 if text[-1].lower() == "k" else 1_000_000
        text = text[:-1]
    if not text.isdigit():
        raise argparse.ArgumentTypeError(
            f"--token-budget 应为正整数,可带 k/m 单位(如 30k、2M),实际为 {raw!r}"
        )
    value = int(text) * scale
    if value <= 0:
        raise argparse.ArgumentTypeError(f"--token-budget 应为正数,实际为 {raw!r}")
    return value


def _parse_skip_domains(raw: str | None) -> tuple[str, ...]:
    """入：``--skip-domains`` 原始值（逗号分隔；缺省空）。出：核验后的名单元组。

    名字不在已接入登记表内＝用法错误（exit 2）——不带着错误名单跑；
    kernel 可跳过（只跑单域的调试 run 用）。

    退出码走 ``SystemExit(2)`` ＋消息自打：``SystemExit("字符串")`` 的 Python
    语义是「打印消息、退出码 1」，与「2＝参数错误」的 CLI 契约不符（外部
    脚本按码分流失败类型），故消息与码分开给。
    """
    if not raw:
        return ()
    names = []
    for token in raw.split(","):
        name = token.strip()
        if not name:
            continue
        if name not in BUILTIN_AGENTS:
            console.print_error(
                f"tuner: --skip-domains 名字不在已接入登记表内：{name!r}"
                f"（已接入：{sorted(BUILTIN_AGENTS)}）"
            )
            raise SystemExit(2)
        if name not in names:
            names.append(name)
    return tuple(names)


def _expand_intent(intent: dict[str, Any]) -> dict[str, Any]:
    """入：``intent`` 意图字典。出：阶段处理器直接读取的顶层参数。

    展开而非让处理器逐层取值：处理器只认顶层键，意图的内部结构不应渗透到各阶段。
    """
    latency = intent.get("latency_slo") or {}
    return {
        "intent_mode": intent.get("mode", "full_loop"),
        "budget_minutes": intent.get("budget_minutes"),
        # 延迟 SLO 两键（毫秒上限；None＝不设）——BASELINE 相位派发摘要任务
        # 时随 `latency_slo` 段落盘，之后 brief 装配与判卷从 baseline.json 读
        "ttft_limit_ms": latency.get("ttft_limit_ms"),
        "tpot_limit_ms": latency.get("tpot_limit_ms"),
        "config": intent.get("config", "e2e_config.yaml"),
        "custom_dataset_path": intent.get("custom_dataset_path"),
        "npu_devices": intent.get("npu_devices"),
        "port": intent.get("port"),
        "max_rounds": intent.get("max_rounds"),
        "total_rounds": intent.get("total_rounds"),
        "token_budget": intent.get("token_budget"),
        # 折算报告的 run 级配置（115修 A 的注入面）：五键的值在调优阶段收口
        # 后才已知，故不走 run 子命令的 CLI 旗、随 intent_json 落库——resume
        # 经此展开进顶层参数，handler 派发与 EV-4 谓词同读 self.params。显式段
        # 缺席时推算兜底接手（结构口刀，11-02）；段缺×盘上也缺的双缺席，
        # EV-4 才 BLOCKED 报人
        "projection": intent.get("projection"),
        "skip_domains": tuple(intent.get("skip_domains") or ()),
    }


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

    与前台同一子命令与旗标；``--detach`` 剥离、换成 ``--detached-child``
    （父侧已验过空目录并已写入监控壳等件，子侧不得重判空目录门）；目录以
    解析后的绝对路径显式传子（``--runs-root`` 不进子进程——目录解析是父侧
    一次性职责）。续体标记随 argv 落进 ``run.proc.json``，取证时一眼可辨。
    """
    argv = [
        "tuner", "run", "--model", args.model, "--run-dir", str(run_dir.resolve()),
        "--detached-child",
    ]
    for flag, value in (
        ("--skip-domains", getattr(args, "skip_domains", None)),
        ("--config", args.config),
        ("--mode", args.mode),
        ("--ttft-limit-ms", getattr(args, "ttft_limit_ms", None)),
        ("--tpot-limit-ms", getattr(args, "tpot_limit_ms", None)),
        ("--budget-minutes", args.budget_minutes),
        ("--max-rounds", args.max_rounds),
        ("--total-rounds", getattr(args, "total_rounds", None)),
        ("--token-budget", getattr(args, "token_budget", None)),
        ("--dataset", args.dataset),
        ("--npu-devices", args.npu_devices),
        ("--port", args.port),
        ("--max-ticks", args.max_ticks),
        ("--agent-max-turns", args.agent_max_turns),
    ):
        if value is not None:
            argv += [flag, str(value)]
    if getattr(args, "as_json", False):
        argv.append("--json")
    return argv


def _resume_child_argv(args: argparse.Namespace, run_dir: Path) -> list[str]:
    """出：detach 子进程的 resume 子命令 argv（不含程序名前缀）。

    ``--detach``/``--foreground`` 剥离、换成 ``--detached-child``（子进程
    据此进前台驱动路径，不再转投）；其余旗标原样转递（unblock／
    accept-artifact 等语义属子进程，父侧不解读）。
    """
    argv = [
        "tuner", "resume", str(run_dir.resolve()),
        "--max-ticks", str(args.max_ticks), "--detached-child",
    ]
    if args.unblock:
        argv.append("--unblock")
    for rel in args.accept_artifact or []:
        argv += ["--accept-artifact", rel]
    for flag, value in (("--agent-max-turns", args.agent_max_turns),):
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
            f"python src/run.py tuner status {run_dir}",
            f"python src/run.py tuner events {run_dir} --since <last_seq> --limit 50",
        ],
    }
    if getattr(args, "as_json", False):
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    console.print_success(f"已转投后台（pid {info.pid}）——日志：{info.log_path}")
    console.print(f"看进度：python src/run.py tuner status {run_dir}")
    console.print(f"看事件：python src/run.py tuner events {run_dir} --since <last_seq>")
    return 0


def _acquire_driver_seat(run_dir: Path):
    """拿驱动席位（单驱动铁律，121 双驱动定谳的修复本体）。出：已进入的
    锁上下文（驱动结束后调 ``__exit__`` 释放）；席位被占时打印拒文并返回
    None（调用方即退）。

    两件套缺一不可：

    * **锁是互斥本体**——``run.driver.lock`` 非阻塞 OS 文件锁，进程消亡
      （含 SIGKILL）自动释放；探活守卫是咨询面（run.pid 覆盖写有竞窗、
      死进程可能没登记），两进程同时到场时后到者拿锁即拒，裁决不依赖
      账有没有写对。
    * **登记是可见面**——前台路径此前不落 run.pid（只有 detach 父侧落），
      ``stop``/``status``/后继 resume 对前台驱动全盲。锁内登记避免两个
      到场者交错写 pid 账。
    """
    from domain_agents.kernel.lifecycle import KernelBusy, exclusive_lock

    try:
        seat = exclusive_lock(run_dir / process.DRIVER_LOCK_NAME)
        seat.__enter__()
    except KernelBusy:
        console.print_error(
            f"驱动锁被占（{process.DRIVER_LOCK_NAME}）——已有进程在驱动此 run，"
            "先 stop 或等其结束再继续"
        )
        return None
    try:
        process.register_driver(run_dir)
    except OSError as exc:
        seat.__exit__(None, None, None)
        console.print_error(f"驱动登记失败（{exc}）——无法续跑")
        return None
    return seat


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
    from tuner.phases import handlers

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
            f"  python src/run.py tuner resume {run_dir}"
        )
    elif outcome.stop_reason == "paused":
        console.print(f"\n停泊可续跑：\n  python src/run.py tuner resume {run_dir}")
    elif outcome.stop_reason == "blocked":
        console.print(
            f"\n排除阻塞原因后可继续：\n  python src/run.py tuner resume {run_dir} --unblock"
        )
    elif outcome.stop_reason == "crashed":
        console.print(
            f"\n崩溃已收口（服务已停、卡与端口已释放）。排查后续跑（无需 --unblock）：\n"
            f"  python src/run.py tuner resume {run_dir}\n"
            f"完整 traceback 另见 run 日志与 events 的 run_stopped"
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
            # 机读出口走裸 print：rich 按终端宽度折行，长值（如停泊文案）会
            # 被折进 JSON 字符串里，消费方当场解析失败（同 _stop/_events 口径）
            print(json.dumps(payload, ensure_ascii=False, indent=2))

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
    stop_reason = run.get("stop_reason")
    from tuner.round_budget import summary
    return {
        "round_budget": summary(store.run_dir),
        "run_id": run["run_id"],
        "model": run.get("model"),
        "phase": run.get("current_phase"),
        "round_no": run.get("round_no"),
        "stop_reason": stop_reason,
        "stop_detail": _stop_detail(store, stop_reason),
        "tasks": {
            state: len(store.tasks_by_state(state))
            for state in (
                "queued",
                "running",
                "succeeded",
                "failed",
                "cancelled",
            )
        },
        "phase_history": [
            {"phase": h["phase"], "exit_reason": h.get("exit_reason")}
            for h in store.phase_history()
        ],
    }


def _stop_detail(store: StateStore, stop_reason: str | None) -> str | None:
    """入：``store`` 控制态、``stop_reason`` run 行登记的停止原因。
    出：同因的最近一条 ``run_stopped`` 事件 detail；无账＝None。

    停泊文案（算子 agent 中断的人话块、熔断账、门禁判据）此前只落事件件与
    run 进程控制台——人隔一阵回来处置时控制台早没了，status 不带它就只剩
    一个「blocked」，要知道 agent 完成到第几轮、现场在哪、续跑从哪接只能
    grep 事件件。解除后 run 行 stop_reason 翻 None，旧账不再回显（同因匹配
    另防「先 blocked 后 closed」这类多次停止回显上一次的文案）。
    """
    if not stop_reason:
        return None
    detail = None
    for row in store.events(event_type="run_stopped"):
        payload = row.get("payload") or {}
        if payload.get("reason") == stop_reason:
            detail = payload.get("detail")
    return str(detail) if detail else None


def _print_status(payload: dict[str, Any], store: StateStore) -> None:
    """入：``payload`` 状态摘要、``store`` 控制态。出：无（按人读格式打印）。"""
    console.print(f"run：{payload['run_id']}（模型 {payload['model'] or '未记录'}）")
    console.print(f"阶段：{payload['phase']}  第 {payload['round_no']} 轮")
    from tuner.round_budget import progress_lines
    for line in progress_lines(payload.get("round_budget")):
        console.print(line)
    if payload["stop_reason"]:
        console.print(
            f"停止原因：{payload['stop_reason']}"
            f"（{STOP_REASON_TEXT.get(payload['stop_reason'], '')}）"
        )
        if payload.get("stop_detail"):
            console.print(payload["stop_detail"])
    tasks = payload["tasks"]
    console.print(
        "任务："
        + "、".join(f"{state} {count}" for state, count in tasks.items() if count)
        or "任务：无"
    )
    failed = store.tasks_by_state("failed")
    if failed:
        console.print("\n最近失败：")
        for row in failed[-5:]:
            console.print(
                f"  {row['task_id']}  {row['kind']}  {row.get('error') or ''}"
            )


# ---------------------------------------------------------------- approve


def _pause(args: argparse.Namespace) -> int:
    """请求协作式暂停：控制文件 + tick 边界生效（run 进程须在跑）。

    入：``args`` pause 子命令参数。出：退出码（没有在跑的进程返回 1）。

    tick 可为分钟到小时级（基线、agent 调起都在 tick 内），停泊等的是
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
                f"已停的 run 直接续跑：python src/run.py tuner resume {run_dir}"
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
            f"停泊后续跑：python src/run.py tuner resume {run_dir}"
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
    from tuner.kernel_stop import stop_spawned_children

    if not process.run_process_alive(run_dir):
        # 死 holder：编排器已不在，统一收队全部域＋kernel 的遗留（v2 §5）。
        # 收队宽限固定 5s（缺省即如此）——args.grace 只约束编排器本体退出，
        # 与收队时长解耦（v2 §6）。
        reports = stop_spawned_children(run_dir, source="tuner stop dead-holder")
        # 修 2b：孤儿服停——编排器在世时轮不到这里（它自己收口停服）；
        # 编排器已死而 serve.pid 还活着＝占着卡与端口的孤儿，照停释放。
        # keep_service_on_stop 不豁免这里：该旗的口径是「停泊后连着服务
        # 排查」，tuner stop 是人明确说拆（v2 §7 与协调器侧同一条决策）。
        service_stopped = _stop_orphan_service(run_dir)
        if reports or service_stopped:
            if args.as_json:
                payload: dict[str, Any] = {"terminated": True}
                if reports:
                    payload["child_exits"] = reports
                if service_stopped:
                    payload["service_stopped"] = True
                print(json.dumps(payload, ensure_ascii=False))
            else:
                console.print_success(
                    "已停止该 run 遗留的域/kernel 插件进程"
                    + ("与孤儿服务" if service_stopped else "")
                )
            return 0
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
    # 活 holder：编排器经 SIGTERM 自行落账＋统一收队（POSIX）；CLI 侧收队是
    # 幂等复核——编排器 SIGKILL 半截账/Windows 硬杀形态的兜底补刀。
    reports = stop_spawned_children(run_dir, source="tuner stop") if stopped else []
    # 121 事故链（1127 插件验证复实锤）：活 holder 正卡在长任务里时收到
    # SIGTERM，40s 宽限内走不到收口第一步（落账/停服），被 SIGKILL 截断——
    # 编排器没停成服，CLI 这条活路此前也不补刀，serve.pid 的 vllm 继续占卡
    # 而界面只见「进程没了」。terminate_run 之后补一次孤儿服停（幂等）：
    # 编排器自己停过了（优雅停）这里是无害空转，被截断时这里就是收尾的
    # 唯一一道闸。1128 起本函数扩到域工作区注册表（见 _stop_orphan_service），
    # agent 自建部署的遗孤同趟收走。
    service_stopped = _stop_orphan_service(run_dir) if stopped else False
    if args.as_json:
        print(
            json.dumps(
                {
                    "terminated": bool(stopped),
                    "pid": pid,
                    "grace_seconds": args.grace,
                    **({"child_exits": reports} if reports else {}),
                    **({"service_stopped": True} if service_stopped else {}),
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
        f"续跑：python src/run.py tuner resume {run_dir}"
    )
    return 0


def _stop_orphan_service(run_dir: Path) -> bool:
    """死 holder 的孤儿服停（修 2b，v2 §7）。出：是否停了（False＝无孤儿）。

    编排器在世时轮不到这里（它的 stopped 收口自己停服）；编排器已死而
    ``baseline/serve.pid`` 还活着＝占着共享集群卡与端口的孤儿，走
    ``ServiceManager.stop`` 停服梯（组 TERM→30s→KILL）释放。幂等：没有
    pid 账／进程已死返回 False。``keep_service_on_stop`` 不豁免这里——
    该旗的口径是「停泊后连着服务排查」，``tuner stop`` 是人明确说拆。

    1128 起扩到**域工作区自建部署**：域 agent 的 vllm 记在各自工作区
    注册表（``domains/*/c*-r*/evidence/model-service``），不在 serve.pid
    账上——只停脊柱服务等于没停 agent 的卡。梯内 ``cleanup_workspace``
    ssh/docker 远端感知、对无注册表工作区是干净 no-op，逐工作区
    fail-soft。与 ``stop_spawned_children`` 的分工：那边杀进程顺带停
    注册表服务（活 pid 在场时）；这里补的是「进程已死、注册表服务成
    遗孤」的形态——两条都到，遗孤无死角。
    """
    stopped_any = False
    from tuner.resources.service import ServiceManager

    try:
        manager = ServiceManager(run_dir)
        if manager.deployed_service() or manager.is_running():
            stopped_any = bool(manager.stop()) or stopped_any
    except OSError:
        pass
    from tuner.kernel_stop import stop_workspace_services

    domains_root = Path(run_dir) / "domains"
    if domains_root.is_dir():
        for workspace in sorted(domains_root.glob("*/c*-r*")):
            if workspace.is_symlink() or not workspace.is_dir():
                continue
            receipt = stop_workspace_services(workspace, Path(run_dir))
            if receipt is not None and receipt.get("stopped"):
                stopped_any = True
    return stopped_any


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


# ---------------------------------------------------------------- process control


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
    if child is not None:
        return child.poll() is not None
    return bool(frame.stopped) and frame.stopped != "blocked"


def _follow(args: argparse.Namespace) -> int:
    """live 终端视图：同终端实时渲染 run 进度（相位/baseline 读数/
    kernel agent 内环工作流/决策路由）。

    两种模式：``--observe-only``＝纯观察既有 run（Ctrl-C 只退观察、不碰 run）；
    缺省＝自起模式——经 ``python src/run.py`` 同解释器拉起 ``tuner run`` 子进程
    （前台形态），Ctrl-C 转发 SIGTERM 给子进程（run 走停泊语义——前台形态
    不落 run.pid、stop 动词够不着，信号转发是唯一干净收尾；前台驱动
    现在自登记 run.pid 后，stop 也能直达——Ctrl-C 转发仍是缺省收尾）。

    渲染面细节见 ``monitor_render.py``；解析层（事件尾随/产物探测）见
    ``monitor.py``——本函数只做进程生命周期与刷新循环。
    """
    import os
    import signal
    import subprocess
    import sys

    from tuner.monitor import RunMonitor
    from tuner.monitor_render import live, snapshot_renderable

    run_dir = Path(args.run_dir).resolve()
    # REMAINDER 会把 run_dir 之后的旗标全数吞进 run_args（含本命令自己的
    # --observe-only——写在 run_dir 后即被吞、observe 恒 False），观察态以
    # run_args 内检为准兜底；透传面以「-- 分隔」为约定（见 follow parser help）
    observe_only = bool(args.observe_only) or "--observe-only" in (args.run_args or [])
    if observe_only:
        args.run_args = []
    child: subprocess.Popen | None = None
    if not observe_only:
        run_args = list(args.run_args or [])
        if run_args[:1] == ["--"]:
            run_args.pop(0)
        # Parse once so follow and the child always refer to exactly one run.
        parser = argparse.ArgumentParser()
        add_tuner_parser(parser.add_subparsers())
        child_args = parser.parse_args(["tuner", "run", *run_args])
        if child_args.run_dir and Path(child_args.run_dir).resolve() != run_dir:
            console.print_error("follow 的目录与 --run-dir 不一致")
            return 2
        if child_args.dry_run or getattr(child_args, "foreground", False):
            console.print_error(
                "follow 自启动模式不支持 --dry-run 或 --foreground"
                "（--detach 已是缺省，无需透传）"
            )
            return 2
        run_args = _run_child_argv(child_args, run_dir)[2:]
        script = _launcher_root() / "src" / "run.py"
        argv = (
            [sys.executable, str(script), "tuner", "run", *run_args]
            if script.is_file()
            else [sys.executable, "-m", "tuner.bootstrap.app", "tuner", "run", *run_args]
        )
        if run_dir.exists() and any(run_dir.iterdir()):
            console.print_error("run 目录已非空；观察既有运行请使用 --observe-only")
            return 1
        run_dir.parent.mkdir(parents=True, exist_ok=True)
        # Keep child output out of Rich's live display, retaining diagnostics.
        log_path = run_dir.with_name(run_dir.name + ".follow.log")
        with log_path.open("a", encoding="utf-8") as log:
            child = subprocess.Popen(
                argv, cwd=Path.cwd(), stdout=log, stderr=subprocess.STDOUT,
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            )

    monitor = RunMonitor(run_dir)
    out_console, view = live()
    stopping = False
    previous_sigint = signal.getsignal(signal.SIGINT)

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
                    # The child may have flushed its final artifacts after poll.
                    view.update(snapshot_renderable(monitor.poll(), console=out_console))
                    break
                time.sleep(0.5)
            if stopping and child is not None and child.poll() is None:
                child.send_signal(signal.SIGTERM)
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    child.kill()
    except KeyboardInterrupt:
        stopping = True
        if child is not None and child.poll() is None:
            child.send_signal(signal.SIGTERM)
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill()
    finally:
        signal.signal(signal.SIGINT, previous_sigint)
        if child is not None and child.poll() is None:
            child.kill()
    if child is not None:
        code = child.wait()
        if stopping:
            # Ctrl+C 已转发 SIGTERM——POSIX 上编排器经档 1 自行落账＋统一
            # 收队；此处的收队是 30s wait 之后的幂等复核（半截账/Windows
            # 硬 terminate 形态的兜底补刀，v2 §5/§6）。
            from tuner.kernel_stop import stop_spawned_children

            stop_spawned_children(run_dir, source="tuner follow Ctrl+C")
        if code:
            console.print_error(f"tuner run 退出码 {code}，详细日志：{log_path}")
        return code
    return 0


def _launcher_root() -> Path:
    """出：仓根（源码树面；入口薄壳在 src/run.py）。"""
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
    Coordinator.reject_retired_run_before_open(run_dir)
    store = _open_store(run_dir)
    if store is None:
        return 1
    run = store.get_run()
    if run is None:
        console.print_error(f"{run_dir} 下没有 run 记录，无法恢复")
        store.close()
        return 1
    # 单驱动守卫（121 双驱动定谳）：探活提到 detach 分支之外——前台路径
    # 此前无守卫，人工连发两次 resume 即两个脊柱驱动同一 run（双派发、
    # 在途误判、双收口）。按 run.pid 探活且豁免自己：detach 两段式的
    # 子进程回前台路径时，run.pid 已是它自己的 pid，不豁免会自拒。
    other = process.another_driver_alive(run_dir)
    if other is not None:
        reason = run.get("stop_reason") or "无停止记录"
        console.print_error(
            f"活进程在场（{other}；停止原因栏：{reason}）。"
            "双驱动写同一控制态有双派发风险——先 stop 或等其结束再 resume"
        )
        store.close()
        return 1
    # 修订门:--token-budget 在此落账(探活守卫已过=无活驱动,单写者纪律)。
    # 停泊态校验+amendment 链+effective 翻新;拒发闸读 effective,修订落地
    # 后自动解除。fail-closed:修订失败(无预算账/非法值/在飞 run)即退出,
    # 不带着旧预算静默续跑。
    if getattr(args, "token_budget", None) is not None:
        from tuner import token_budget

        stop_reason = run.get("stop_reason") or ""
        if stop_reason not in token_budget.AMENDABLE_STOP_REASONS:
            console.print_error(
                f"run 停止原因栏为 {stop_reason or '(running/未停)'}——token 预算修订"
                "只对停泊态开放(活驱动在场时改预算=双写账面)"
            )
            store.close()
            return 1
        try:
            amended = token_budget.amend(run_dir, args.token_budget)
        except ValueError as exc:
            console.print_error(f"token 预算修订失败：{exc}")
            store.close()
            return 1
        console.print(
            f"token 预算已修订：{amended['amendments'][-1]['old']:,} → "
            f"{amended['effective_tokens']:,}(第 {len(amended['amendments'])} 次修订,剩余"
            "由计量面刷新)"
        )
    # 缺省（非 --foreground）：探活过后转投子进程，父侧即返回；子进程带
    # 续体标记回前台路径拿驱动锁（1209 死因刀：缺省独立会话起跑，会话
    # 拆线不再连带杀驱动）。续体标记排除在外——子进程就是这条路径的
    # 终点，再转投＝无限自循环（1215 实机 26 代实锤）。
    if not getattr(args, "foreground", False) and not getattr(
        args, "detached_child", False
    ):
        store.close()
        return _detach(args, run_dir, _resume_child_argv(args, run_dir))
    params = _params_from_run(run)
    if args.agent_max_turns is not None:
        params["agent_max_turns"] = args.agent_max_turns
    store.close()
    # 老目录补装/内容刷新（幂等）：run 目录里的人面会话要能 /tuner
    sc.materialize_monitor_skill(run_dir)

    # 驱动席位：锁互斥＋自登记（见 _acquire_driver_seat docstring）。探活
    # 守卫是给好人话的咨询面，这里才是裁决——即便绕守卫并发到场（测试注
    # 入形态），后到者也在锁上被拒，单驱动不变。
    seat = _acquire_driver_seat(run_dir)
    if seat is None:
        return 1
    try:
        return _resume_drive(args, run, run_dir, params)
    finally:
        seat.__exit__(None, None, None)


def _resume_drive(
    args: argparse.Namespace,
    run: dict[str, Any],
    run_dir: Path,
    params: dict[str, Any],
) -> int:
    """前台驱动循环（席位已持有；_resume 的循环段，锁由调用方释放）。"""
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
            # 解除走 coordinator.unblock：同时更新内存态与盘上阶段快照。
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
        # 恢复沿用原预算配置。coordinator 用首次创建时间还原任务截止，
        # 角色的开始与截止时间也从既有预算记录恢复，不重新发放时间。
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
    params = {"model": run.get("model"), "intent": intent, **_expand_intent(intent)}
    # 预算以 runs 表为准：它是 run 创建时登记的权威值
    if run.get("budget_minutes") is not None:
        params["budget_minutes"] = run["budget_minutes"]
    return params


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

        python src/run.py tuner code-id --expect 'if not plan.get("benchmark_command")'

    配套的顺序纪律是**装 → 验 → 才起进程，三步不交叠**。本命令只占第二步；把它和
    启动写进同一条 shell 调用就会退化成那次白跑的形状——后台启动立即返回，而安装
    还在写文件。
    """
    from tuner.state import codeid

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
    """入：``text`` 待查文本。出：它是否出现在装好的代码源码里。

    读的是 ``tuner`` 与 ``domain_agents`` 两个顶层包的安装目录（由各自
    ``__file__`` 推出），而不是当前工作目录——在仓库里敲这个命令时两者可能
    不是同一份，而本命令的全部意义就在于区分它们。

    范围与 :func:`tuner.state.codeid.compute` 的身份同覆盖（两包全部 ``.py``）。
    历史教训（单包时代的假阴性）：探针范围小于装进包里的字符串面时，验证方只能
    grep 手工补验，而这道门本该一道命令关死（真机首装验出）。
    """
    from tuner.state.codeid import _IDENTITY_PACKAGES

    for name in _IDENTITY_PACKAGES:
        try:
            module = __import__(name)
            root = Path(module.__file__).resolve().parent
            for path in sorted(root.rglob("*.py")):
                if "__pycache__" in path.parts:
                    continue
                if text in path.read_text(encoding="utf-8", errors="replace"):
                    return True
        except (ImportError, AttributeError, TypeError, OSError):
            continue
    return False


# ---------------------------------------------------------------- store access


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
