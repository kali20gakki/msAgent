"""性能数据采集的执行器（PROFILE 阶段；collect/parse 兼供 E2E_VALIDATE）。

六个动作：

- ``profile.plan`` 按已解析配置与基线吞吐计算采集计划：负载形状、采集窗口与请求数。
- ``profile.collect`` 执行一次采集。压测负载持续运行期间，经服务的采集起止端点
  划定窗口，落盘 CANN 原始数据。归档位置按 ``archive_scope`` 分流：``attribution``
  （缺省）落 ``round-N/profiling/``（G 侧归因采集）；``e2e`` 落
  ``round-N/e2e/profiling/``（Q 轮复验采集——vllm-operator-e2e-test Step 4.2 的
  「后」侧数据，与 G 侧同轮同负载名不同目录，混放会让 Q 轮归档覆盖 G 侧已解析
  的原始数据）。
- ``profile.parse`` 离线解析原始数据，生成交付件。服务进程内无法解析，必须另起
  进程；数据量大时耗时可达数十分钟。解析完成即为每个 rank 落一份 per-op×shape
  预聚合摘要表（刀④ 刀E：MB 级 shape 明细的超限直读面）。
- ``profile.op_mfu`` 从已解析的采集交付件解析目标算子 MFU（Step 4.3——复用
  ``op-mfu-profiler`` 的解析逻辑，即 ``msprof-analyze -m operator_mfu``）。
- ``profile.validate`` 校验三个交付件存在且非空，并做 TP 组跨 rank 完备性核验
  （刀③ 刀D：计数/体积信号分叉的 rank 记 truncated，摘出归因输入）。
- ``profile.cleanup`` 清理若干轮之前的原始数据，仅删原始数据目录，不动归一化产物。

采集窗口必须落在稳态负载段内：首批请求触发即时编译与缓存预热，耗时异常，故起始
前需等待并发达峰。窗口时长有硬上限，超限的采集计划由阶段谓词直接拒绝。
"""

from __future__ import annotations

import csv
import io
import json
import shutil
import sqlite3
import statistics
import time
from pathlib import Path
from typing import Any

from tuner.executors.base import (
    ERROR_CONTRACT,
    ERROR_ENVIRONMENT,
    ERROR_SCRIPT,
    ERROR_TIMEOUT,
    ExecutorDeps,
    aisbench_env,
    artifact,
    failed,
    succeeded,
)
from tuner.resources import http
from tuner.tasks.model import RunnerContext, TaskResult

__all__ = ["cleanup", "collect", "op_mfu", "parse", "plan", "register", "validate"]

E2E_SKILL = "vllm-operator-e2e-test"
# 交付件，缺一不可：缺了归因阶段无从读取热点。
# **按负载类型区分**：真机实测（窗口 70s 与 200s 各验证一次）prefill 类负载
# 只产时间线级产物（trace_view / api_statistic / task_time），不产算子级统计
# （op_statistic / kernel_details / operator_details / step_trace_time）——加大
# 采集窗口数据量不变，故非数据量不足而是该负载类型天然如此。归因仍可从
# decode 侧取得算子级热点；两类负载的设计目的之一本就是覆盖不同形状。
DELIVERABLES = ("trace_view.json", "op_statistic.csv", "kernel_details.csv")
# 仅要求时间线级产物的负载（prefill 型）：input 远大于 output，单个请求的计算
# 集中在预填充，decode 循环中的算子执行记录极少
TIMELINE_ONLY_DELIVERABLES = ("trace_view.json", "api_statistic.csv", "task_time.csv")
# 判定 prefill 型的输入输出长度比阈值（经验值）
PREFILL_RATIO = 4.0
# 分析面交付件全集——与 skill 线等价视野。上方两个必需集只管采集校验（缺一拦）；
# 本清单管「有什么可读」的呈报面：外部 agent 经任务书只读白名单拿到这些件，
# 清单缺项＝agent 看不见。27B 教训：communication 件不在必需集＝不在交付面，
# agent 守「op_statistic 为唯一依据」窄口径时通信热点整族缺席（op_statistic
# 只含 AI_Core 算子、天然零通信行，通信耗时的数据源在 kernel_details 的
# COMMUNICATION 类行与 communication 件里）。
# present-if-present：清单外的落盘伴件（analyse.done、*.db）是解析痕迹不是分析
# 输入，不在此列。
ANALYTICAL_DELIVERABLES = (
    "trace_view.json",
    "op_statistic.csv",
    "kernel_details.csv",
    "operator_details.csv",
    "communication.json",
    "communication_matrix.json",
    "step_trace_time.csv",
    "api_statistic.csv",
    "task_time.csv",
    # 刀④ 刀E：机器预聚合的 per-op×shape 摘要表（解析期伴生，见
    # OP_SHAPE_SUMMARY_NAME）。入 canon＝入双通道可见面（提示词在场分析件＋
    # get_state）——写盘了而 AI 不知道它存在，等于没写（c5b7416 教训）。
    "op_shape_topn.csv",
)

# 跨 rank 完备性核验的计数件优先序（刀③ 刀D）。kernel 明细行数对采集截断最
# 敏感：真机锚＝30B decode_128 四 rank 前向计数 517/512/139/139，而 TP allreduce
# 锁步物理上不允许前向数分叉——分叉即截断假象（rank2/3 原始体积也恰减半：
# 2841/2566/1139/1140MB，vs prefill_2048 四 rank 2.4-2.7GB 齐整）。该假象曾进
# 30B round-1 归因叙述被当「rank 前向差异」发现，机器面此前只验「产物在场」
# （且只看第一个 rank 的交付件），不验跨 rank 一致性。
RANK_COUNT_FILES = (
    "kernel_details.csv",
    "op_statistic.csv",
    "api_statistic.csv",
    "task_time.csv",
)
# 判截断的信号比：信号低于组内最大者该比例的 rank 记 truncated。真机锚上截断
# rank 计数比 ~0.27、体积比 ~0.40，齐整 rank ≥0.89——0.5 居中分界，两侧都有余量。
TRUNCATED_SIGNAL_RATIO = 0.5

# 产物通道减面三常量。动因＝30B 真机末会话撞 14.3MB operator_details.csv
# 超读取上限，拒文建议「改用更有针对性的请求」是死路——消费方拿不到 shape
# 级明细的可读入口。摘要表＝shape 级明细的**直读面**：按 (Name, Input Shapes)
# 聚合计数与 Device Total Duration、按总耗时降序取 topN，<100KB 落在交付件旁边。
OP_SHAPE_SUMMARY_NAME = "op_shape_topn.csv"
OP_SHAPE_TOPN = 500
# 摘要表字节预算（工单红线「<100KB」）。行数帽之外再加字节帽：长 shape 串下
# 500 行可超 100KB，超预算即停在行边界——摘要表自己先超限就是把死路换个名字。
OP_SHAPE_SUMMARY_BUDGET = 100 * 1024


def required_deliverables(
    load_name: str | None,
    *,
    input_len: int | None = None,
    output_len: int | None = None,
) -> tuple[str, ...]:
    """入：``load_name`` 负载名、``input_len`` 与 ``output_len`` 该负载的输入输出长度。
    出：该负载应校验的交付件元组。

    按 input/output 长度比判定负载类型（比值 ≥ ``PREFILL_RATIO`` 为 prefill 型，
    只产时间线级产物）。**长度以显式参数为准**——它来自 ``plan.json``，是规划阶段
    落盘的权威值；负载名是人写的自由文本，不该承载语义。仅在取不到长度时才退回
    解析名字中的数字（形如 ``prefill_2048_512``），这只是兜底。

    两者都取不到时按 decode 型从严要求——归因依赖算子级统计，宁误拦不误放。
    """
    if input_len is not None and output_len is not None:
        try:
            ratio = int(input_len) / int(output_len)
        except (ValueError, ZeroDivisionError):
            ratio = 0.0
        return TIMELINE_ONLY_DELIVERABLES if ratio >= PREFILL_RATIO else DELIVERABLES

    import re

    numbers = re.findall(r"\d+", str(load_name or ""))
    if len(numbers) >= 2:
        try:
            ratio = int(numbers[0]) / int(numbers[1])
        except (ValueError, ZeroDivisionError):
            ratio = 0.0
        if ratio >= PREFILL_RATIO:
            return TIMELINE_ONLY_DELIVERABLES
    return DELIVERABLES


def plan_load_lengths(run_dir: Path, round_no: int) -> dict[str, tuple[int, int]]:
    """入：``run_dir`` run 目录、``round_no`` 轮号。
    出：``负载名 -> (input_len, output_len)``；计划不可读或字段缺失时为空字典。

    负载类型的权威依据来自采集计划而非目录名——计划是规划阶段落盘的，而目录名
    由用户在配置里自由命名。
    """
    path = run_dir / f"round-{round_no}" / "profiling" / "plan.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    loads = data.get("loads") if isinstance(data, dict) else None
    if not isinstance(loads, list):
        return {}
    lengths: dict[str, tuple[int, int]] = {}
    for item in loads:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        in_len = item.get("input_len")
        out_len = item.get("output_len")
        if name and in_len is not None and out_len is not None:
            try:
                lengths[str(name)] = (int(in_len), int(out_len))
            except (TypeError, ValueError):
                continue
    return lengths


# 并发达峰所需时间，采集窗口须在此之后开始
DEFAULT_RAMP_UP_SEC = 20
# 压测时长相对采集窗口的余量，用于爬坡与收尾
PRESSURE_MARGIN_SEC = 40
WINDOW_HARD_CAP_SEC = 300
DEFAULT_WINDOW_SEC = 60
# /stop_profile 请求本身的等待上限。昇腾 profiler 停止即同步解析（数分钟），
# 超时只是"还没解析完"、不是"停止失败"——超时后转入等产物目录
# （parse_timeout_sec），产物在即成功。不要再拉这个值去覆盖解析时间，
# 解析有自己的旋钮。
DEFAULT_STOP_TIMEOUT_SEC = 30.0
# stop 超时后等 profiler 解析落盘的上限（缺省 20 分钟——慢设备按量可再调）
DEFAULT_PARSE_TIMEOUT_SEC = 1200.0

# 离线解析的超时按数据量伸缩。真机实测（昇腾 910B3，Qwen2.5-Coder-0.5B）：
# prefill 1.4 MB/卡 用 30.9 s，decode 476 MB/卡 用 503.0 s——即固定开销约 30 s、
# 边际速率约 1 s/MB，以线性为主。取 2 倍安全系数：3 GB/卡约需 51 分钟，固定
# 1 小时的余量过薄，故改为按量计算而非固定值。
PARSE_OVERHEAD_SEC = 120.0
PARSE_SEC_PER_MB = 2.0
PARSE_MIN_TIMEOUT_SEC = 600.0


def plan(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """计算采集计划。

    入：``context.task.params`` 支持 ``resolved``（已解析配置，其 ``profiling``
    段给出窗口与负载形状）、``baseline_throughput``（基线吞吐，用于推算请求数）、
    ``round_no``。
    出：成功时产物为 ``round-N/profiling/plan.json``，指标含负载数与窗口时长；
    窗口超过硬上限或负载不足两类时判失败。

    请求数按"窗口时长 × 预期吞吐 + 预热量"推算：请求发完而窗口未满，采集到的
    就是空转段。
    """
    params: dict[str, Any] = context.task.params
    resolved = params.get("resolved") or _load_resolved(deps)
    profiling = (resolved or {}).get("profiling") or {}

    # 窗口取值：显式给定的 0 不得被静默改写为默认值，故按"是否为 None"判断缺省
    window = params.get("window_seconds")
    if window is None:
        window = profiling.get("window_seconds")
    if window is None:
        window = DEFAULT_WINDOW_SEC
    window = int(window)
    if window > WINDOW_HARD_CAP_SEC:
        return failed(
            f"采集窗口 {window}s 超过硬上限 {WINDOW_HARD_CAP_SEC}s"
            "——把 window_seconds 改成不超过硬上限后重提",
            ERROR_CONTRACT,
        )
    loads = params.get("loads") or profiling.get("loads") or []
    if len(loads) < 2:
        return failed(
            f"采集负载仅 {len(loads)} 类，至少需覆盖 decode 型与 prefill 型两类"
            "——在 profiling 配置里补齐两类负载后重提",
            ERROR_CONTRACT,
        )

    warmup = int(profiling.get("warmup_rounds", 3))
    throughput = float(params.get("baseline_throughput") or 0.0)
    round_no = int(params.get("round_no", context.task.round_no))

    entries = []
    for load in loads:
        # 窗口可按负载单独配置：prefill 类单请求耗时长，同样窗口内完成的请求数
        # 少得多，可能需要比 decode 类更长的窗口才能采到足够数据。缺省回落到
        # 全局窗口。显式给定的 0 不得被改写，故按"是否为 None"判断。
        raw_load_window = load.get("window_seconds")
        load_window = window if raw_load_window is None else int(raw_load_window)
        if load_window > WINDOW_HARD_CAP_SEC:
            return failed(
                f"负载 {load.get('name')} 的采集窗口 {load_window}s 超过硬上限"
                f" {WINDOW_HARD_CAP_SEC}s"
                "——把该负载的 window_seconds 改小后重提",
                ERROR_CONTRACT,
            )
        # 输出长度决定单请求产出的 token 数，据此把吞吐换算为请求数
        output_len = int(load.get("output_len") or 1)
        expected = (
            int(load_window * throughput / output_len) + warmup if throughput else 0
        )
        raw_load_pressure = load.get("pressure_time")
        load_pressure = (
            load_window + PRESSURE_MARGIN_SEC
            if raw_load_pressure is None
            else int(raw_load_pressure)
        )
        entries.append(
            {
                "name": load.get("name"),
                "input_len": load.get("input_len"),
                "output_len": load.get("output_len"),
                "window_seconds": load_window,
                "num_prompts": max(expected, int(load.get("num_prompts") or 0)),
                "pressure_time": load_pressure,
            }
        )

    plan_path = deps.run_dir / f"round-{round_no}" / "profiling" / "plan.json"
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(
        json.dumps(
            {"round_no": round_no, "window_seconds": window, "loads": entries},
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    rel = plan_path.relative_to(deps.run_dir).as_posix()
    return succeeded(
        artifacts=[artifact(rel, "profile_plan")],
        metrics={"loads": len(entries), "window_seconds": window},
    )


def collect(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """执行一次采集。

    入：``context.task.params`` 需含 ``load``（计划中的一项负载）与 ``port``；
    支持 ``ramp_up_sec``（等待并发达峰的时长）、``profiler_dir``（服务侧原始数据
    落盘目录，缺省时从已解析配置取）、``round_no``、``archive_scope``
    （``attribution``（缺省）＝G 侧归因采集，落 ``round-N/profiling/``；``e2e``＝
    Q 轮复验采集，落 ``round-N/e2e/profiling/``）。
    出：成功时指标含原始数据目录与实际窗口时长；采集端点返回非 2xx、或窗口结束后
    未出现原始数据目录时判失败。

    本动作不产生交付件——原始数据须由 ``profile.parse`` 离线解析后才可用，故此处
    不声明产物。
    """
    params: dict[str, Any] = context.task.params
    load = params.get("load")
    if not isinstance(load, dict):
        return failed(
            "缺少负载描述（load），无法执行采集"
            "——派发参数里带上采集计划中的负载项（load）后重提",
            ERROR_CONTRACT,
        )
    port = int(params.get("port") or 0)
    if port <= 0:
        return failed(
            "缺少服务端口，无法发出采集请求——派发参数里带上 port 后重提",
            ERROR_CONTRACT,
        )

    resolved = params.get("resolved") or _load_resolved(deps) or {}
    round_no = int(params.get("round_no", context.task.round_no))
    load_name = str(load.get("name") or "load")
    # 归档目录按用途分流：G 侧（attribution）阶段门禁扫 round-N/profiling/<负载>/
    # 下的交付件，故原始数据最终须落在此处；Q 轮（e2e）走 round-N/e2e/profiling/，
    # 与 G 侧同轮同负载名不同目录——collect 归档对同名目标先 rmtree 再 move，
    # 两种用途不分开会让 Q 轮归档把 G 侧已解析的原始数据整目录覆盖掉
    archive_scope = str(params.get("archive_scope") or "attribution")
    scope_dir = "e2e/profiling" if archive_scope == "e2e" else "profiling"
    archive_dir = deps.run_dir / f"round-{round_no}" / scope_dir / load_name / "raw"

    # 服务侧的实际落盘目录。该路径在服务启动时随 --profiler-config 固定，且对整个
    # run 只有一处——轮号与负载名在启动时都还未知，故不可能是 per-load 路径。采集
    # 结束后须从这里取出本次新增的数据再归档。
    profiler_dir = params.get("profiler_dir") or _profiler_output_dir(resolved)
    if not profiler_dir:
        return failed(
            "无法确定服务侧 profiler 落盘目录：已解析配置的 serve_command 中缺"
            " --profiler-config，且无 profiler_output_dir"
            "——在 e2e 配置的 serve_command 里带上 --profiler-config"
            "（或写明 profiler_output_dir）后重跑",
            ERROR_CONTRACT,
        )
    profiler_dir = Path(profiler_dir)
    profiler_dir.mkdir(parents=True, exist_ok=True)
    before = {p.name for p in profiler_dir.iterdir() if p.is_dir()}

    # 窗口与压测时长：显式给定的 0 不得被改写为默认值，故按"是否为 None"判断缺省
    raw_window = load.get("window_seconds")
    window = DEFAULT_WINDOW_SEC if raw_window is None else int(raw_window)
    raw_pressure = load.get("pressure_time")
    pressure_time = (
        window + PRESSURE_MARGIN_SEC if raw_pressure is None else int(raw_pressure)
    )
    log_path = archive_dir.parent / "collect.log"

    args = [
        "--mode",
        "pressure",
        "--work-dir",
        str(archive_dir.parent / "pressure"),
        "--exec",
        "--pressure-time",
        str(pressure_time),
        "--host",
        str(params.get("host", "127.0.0.1")),
        "--port",
        str(port),
        "--model-name",
        str(
            params.get("model_name")
            or (resolved.get("aisbench_args") or {}).get("model_name", "")
        ),
        "--model-path",
        str(
            params.get("model_path")
            or (resolved.get("aisbench_args") or {}).get("model_path", "")
        ),
        "--input-len",
        str(load.get("input_len", 128)),
        "--output-len",
        str(load.get("output_len", 128)),
    ]
    if load.get("num_prompts"):
        args += ["--num-prompts", str(load["num_prompts"])]
    # AISBench 装在独立环境（venv/conda）时，裸 `ais_bench` 不在 PATH 上——
    # 必须先 source 那条激活命令。真机实锤（同事机器 run
    # …20261118031245）：PREFLIGHT 正确探到并记下了
    # `aisbench_env_cmd: source …/aisbench-system/bin/activate`，BASELINE 的
    # bench.perf 也传了，**只有这里漏传**，于是压测进程起来就报「命令不存在:
    # ais_bench」立刻退出 → collect 三次都判「压测负载在采集开始前已退出」→
    # L4 熔断，PROFILE 过不去。
    # 这是「修一半的刀」：env_cmd 从动作参数改读 resolved 单源那次，
    # 给 bench.perf 与 PREFLIGHT 探针都加上了，漏了压测这一处。
    env_cmd, _ = aisbench_env(resolved, params)
    if env_cmd:
        args += ["--env-cmd", env_cmd]

    try:
        process = deps.scripts.spawn(
            E2E_SKILL, "gen_aisbench_cmd.py", args, log_path=log_path
        )
    except FileNotFoundError as exc:
        return failed(f"压测脚本不可用：{exc}", ERROR_ENVIRONMENT)

    base_url = f"http://{params.get('host', '127.0.0.1')}:{port}"
    stop_timeout = float(params.get("stop_timeout_sec", DEFAULT_STOP_TIMEOUT_SEC))
    timed_out_stop = False
    try:
        # 等待并发达峰：首批请求触发即时编译与缓存预热，此段数据不具代表性
        time.sleep(float(params.get("ramp_up_sec", DEFAULT_RAMP_UP_SEC)))
        if process.poll() is not None:
            return failed("压测负载在采集开始前已退出，窗口无法对齐", ERROR_SCRIPT)

        started = deps.post(f"{base_url}/start_profile")
        if not 200 <= started < 300:
            return failed(f"启动采集失败，服务返回 {started}", ERROR_SCRIPT)

        window_started = time.monotonic()
        time.sleep(window)
        # 窗口在 sleep 结束处结束——stop 之后的同步解析耗时是解析等待，
        # 不是采集窗口（此前混进窗口，30 秒计划窗被报成 300+ 秒）。
        actual_window = time.monotonic() - window_started
        parse_started = time.monotonic()
        code, _failure = deps.post_detail(f"{base_url}/stop_profile", stop_timeout)
        if code == http.POST_TIMEOUT:
            # 昇腾 profiler 停止即同步解析，耗时数分钟——超时只是"还没解析完"，
            # 不是"停止失败"。不重试（重复 stop 会在解析未完时撞进行中的采集）、
            # 不判败：转入下面等原始数据目录出现，产物在即采集成功。
            timed_out_stop = True
        elif code == http.POST_FAILED:
            return failed(
                "停止采集失败：连接不可达（服务未起或已退出）——核对服务存活",
                ERROR_SCRIPT,
            )
        elif not 200 <= code < 300:
            return failed(f"停止采集失败，服务返回 {code}", ERROR_SCRIPT)
    finally:
        _terminate(process, timeout_sec=float(params.get("drain_timeout_sec", 120)))

    # 解析等待与采集窗口分账：等产物目录出现。旋钮读序＝parse_timeout_sec（新）
    # > flush_timeout_sec（既有旋钮，任务参数在用）> 缺省 1200s——stop 超时的
    # 情形解析还在跑，缺省比旧 300s 宽（昇腾同步解析数分钟）。
    parse_timeout = float(
        params.get("parse_timeout_sec", params.get("flush_timeout_sec", DEFAULT_PARSE_TIMEOUT_SEC))
    )
    produced = _wait_for_new_dirs(
        profiler_dir, before, timeout_sec=parse_timeout
    )
    if not produced:
        if timed_out_stop:
            return failed(
                f"停止采集超时（{stop_timeout:.0f}s）后 {parse_timeout:.0f}s 内 "
                f"{profiler_dir} 下仍未出现原始数据目录——profiler 解析未完成或采集"
                "没停成，核对服务日志；stop_timeout_sec/parse_timeout_sec 可调",
                ERROR_TIMEOUT,
            )
        return failed(f"采集结束后 {profiler_dir} 下未出现原始数据目录", ERROR_TIMEOUT)

    # 归档：把本次新增的 ascend_pt 目录移入 round-N/profiling/<负载>/raw/。
    # 用移动而非复制——单卡原始数据可达数 GB，复制既慢又使同一份数据在磁盘上
    # 占两份；服务侧落盘目录本就是中转位置，run 目录才是归档位置。
    archive_dir.mkdir(parents=True, exist_ok=True)
    archived: list[str] = []
    for source in produced:
        target = archive_dir / source.name
        try:
            if target.exists():
                shutil.rmtree(target, ignore_errors=True)
            shutil.move(str(source), str(target))
        except OSError as exc:
            return failed(
                f"归档原始数据失败（{source} → {target}）：{exc}", ERROR_ENVIRONMENT
            )
        archived.append(target.name)

    return succeeded(
        metrics={
            "load": load.get("name"),
            "raw_dir": str(archive_dir),
            "archived": archived,
            "profiler_output_dir": str(profiler_dir),
            "window_seconds": round(actual_window, 1),
            "parse_wait_seconds": round(time.monotonic() - parse_started, 1),
            **({"stop_timed_out": True} if timed_out_stop else {}),
        }
    )


def parse(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """离线解析采集的原始数据。

    入：``context.task.params`` 需含 ``raw_dir``（归档后的原始数据目录）；
    支持 ``python``（带 torch_npu 的解释器）与 ``timeout_sec``。
    出：成功时产物为该负载要求的交付件；解析失败或交付件未生成时判失败。

    **逐 rank 解析**：张量并行下每张卡各落一份 ``rank{N}_..._ascend_pt``，解析函数
    只接受单个 ascend_pt 目录，故对归档目录下的每一份分别解析。**已完成（有
    analyse.done）的 rank 跳过**——解析耗时随数据量增长，任务级重试从头再来会使
    已完成的 rank 白跑（真机实测单 rank 可达 100 分钟）。

    解析须在服务进程之外进行（服务进程内解析会被 torch_npu 拒绝）。超时按数据量
    计算（固定开销 + 边际速率 × MB），针对单个 rank。
    """
    params: dict[str, Any] = context.task.params
    raw_dir = params.get("raw_dir")
    if not raw_dir:
        return failed(
            "缺少原始数据目录（raw_dir）"
            "——派发参数里带上 raw_dir（采集归档目录）后重提",
            ERROR_CONTRACT,
        )
    raw_path = Path(raw_dir)
    if not raw_path.is_dir():
        return failed(
            f"原始数据目录不存在：{raw_path}"
            "——先核对路径是否写对，或先跑采集生成原始数据后重提",
            ERROR_CONTRACT,
        )

    started_at = time.monotonic()
    targets = _ascend_pt_dirs(raw_path)
    if not targets:
        return failed(
            f"{raw_path} 下未找到 ascend_pt 目录，无可解析的原始数据"
            "——先重跑采集使原始数据落盘，再重提解析",
            ERROR_CONTRACT,
        )

    # 跳过已解析完成的 rank：解析耗时随数据量增长（真机实测 5.2GB 原始约 100 分钟），
    # 且解析器有完成标记（analyse.done）。任务级重试若从头再来，之前已完成的 rank
    # 白跑一遍——真机上一次重试即多耗数小时。以完成标记而非产物存在性判断：
    # 产物可能在解析中途生成而不完整。
    pending = [
        t
        for t in targets
        if not _nonempty(t / "ASCEND_PROFILER_OUTPUT" / "analyse.done")
    ]
    skipped = [t.name for t in targets if t.name not in {p.name for p in pending}]
    if not pending:
        # 全部 rank 已解析（重试/续跑形态）。摘要表同样在此生成：早先解析的
        # rank 此刻补上（幂等，已生成即跳过）——不补的话旧 rank 没有可读入口。
        return succeeded(
            metrics={
                "output_dir": str(_find_profiler_output(raw_path) or raw_path),
                "deliverables": 0,
                "ranks": len(targets),
                "skipped_completed": skipped,
                "op_shape_summaries": _write_op_shape_summaries(targets),
                "elapsed_sec": round(time.monotonic() - started_at, 1),
            },
        )

    runner = deps.scripts
    # 超时按单个 rank 的数据量计算：各 rank 分别解析，故以其中最大者为准
    sizes_mb = {t.name: _dir_size(t) / 1024 / 1024 for t in targets}
    explicit = params.get("timeout_sec")
    timeout_sec = (
        float(explicit)
        if explicit is not None
        else max(
            PARSE_MIN_TIMEOUT_SEC,
            PARSE_OVERHEAD_SEC + max(sizes_mb.values(), default=0.0) * PARSE_SEC_PER_MB,
        )
    )
    # 解析须用带 torch_npu 的解释器，不能用控制面自身的——后者在隔离工具环境里。
    # 预检阶段已探明并落盘，此处取用；两处不一致会使预检通过而解析失败。
    interpreter = params.get("python") or _preflight_torch_npu_python(deps)
    for target in pending:
        command = [
            interpreter or runner.python,
            "-c",
            f"from torch_npu.profiler.profiler import analyse; analyse({str(target)!r})",
        ]
        returncode, stdout, stderr = runner._executor(  # noqa: SLF001 - 解析非 skill 脚本
            command,
            cwd=None,
            env=None,
            timeout=timeout_sec,
        )
        if returncode != 0:
            tail = (stderr or stdout or "").strip()[-400:]
            return failed(f"离线解析失败（{target.name}）：{tail}", ERROR_SCRIPT)

    output_dir = _find_profiler_output(raw_path)
    if output_dir is None:
        return failed(
            f"解析返回成功，但 {raw_path} 下未生成 ASCEND_PROFILER_OUTPUT"
            "——先核对解析日志的输出，再重跑",
            ERROR_CONTRACT,
        )

    # 刀④ 刀E：解析完成即落预聚合摘要（每个 rank 一份；幂等，已生成即跳过）
    op_shape_summaries = _write_op_shape_summaries(targets)

    # raw_path 形如 <load>/raw；外部传入单份 ascend_pt 时取其祖先链上的负载名
    load_name = (
        raw_path.parent.parent.name if raw_path.name == "raw" else raw_path.parent.name
    )
    in_len, out_len = plan_load_lengths(
        deps.run_dir, int(params.get("round_no", context.task.round_no))
    ).get(load_name, (None, None))
    required = required_deliverables(load_name, input_len=in_len, output_len=out_len)
    artifacts = []
    for name in required:
        target = output_dir / name
        if _nonempty(target):
            artifacts.append(
                artifact(_relative(target, deps.run_dir), "profile_deliverable")
            )
    return succeeded(
        artifacts=artifacts,
        metrics={
            "output_dir": str(output_dir),
            "deliverables": len(artifacts),
            "ranks": len(targets),
            # 耗时与数据量一并记录：超时策略的参数据此校准，真模型的量级与小模型
            # 相差两个数量级，只有积累实测值才能验证线性外推是否成立
            "skipped_completed": skipped,
            "op_shape_summaries": op_shape_summaries,
            "elapsed_sec": round(time.monotonic() - started_at, 1),
            "raw_size_mb": {name: round(mb, 1) for name, mb in sizes_mb.items()},
            "timeout_sec": round(timeout_sec, 1),
        },
    )


def op_mfu(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """解析目标算子 MFU（vllm-operator-e2e-test Step 4.3——复用 op-mfu-profiler 的解析逻辑）。

    入：``context.task.params`` 需含 ``raw_dirs``（采集归档目录列表，其下各
    ``*_ascend_pt`` 已由 ``profile.parse`` 离线解析出 ``ASCEND_PROFILER_OUTPUT``）
    与 ``op``（目标算子名，归因交接的 selected 候选）；支持 ``python``（带 torch_npu
    的解释器，msprof-analyze 与之同环境）、``output``（聚合 JSON 落点）、``side``
    （仅记入指标，区分 baseline/optimized 两侧的派发）、``timeout_sec``。
    出：成功且匹配到样本时产物为单份聚合 JSON——``mfu`` 键即
    ``e2e_projection_report.py --op-mfu-*`` 的消费键；**零样本时同样成功但零产物**：
    MFU 是可选证据（skill Step 5 的 ``--op-mfu-*`` 本就是可选参），采集侧未开
    FLOPs 打点（服务侧 ``--profiler-config`` 渲染面不含 with_flops/mstx）或导出
    未含 Db 时 ``OperatorMFU`` 天然为空，这不是本任务的失败，不得挡折算报告；
    样本数与各源原因记进 metrics，让「量不到」在任务库里可见而非静默。

    逐源跑 ``msprof-analyze --agent -m operator_mfu``（op-mfu-profiler 分析段的
    机器面），``-d`` 传归档目录——与其 ``on_trace_ready`` 语义一致（ascend_pt 的
    父目录，op-mfu-profiler 标注的最高频误用点就是传成 ascend_pt 本身）；随后读
    各源 ``cluster_analysis.db`` 的 ``OperatorMFU`` 表，按 ``op_name`` 子串匹配
    （大小写不敏感）目标算子，全源合并取中位——与吞吐多轮取中位同族口径。
    """
    params: dict[str, Any] = context.task.params
    raw_dirs = params.get("raw_dirs")
    if not isinstance(raw_dirs, list) or not raw_dirs:
        return failed(
            "缺少原始数据目录列表（raw_dirs）"
            "——派发参数里带上归档目录列表（采集与解析完成后）后重提",
            ERROR_CONTRACT,
        )
    op = str(params.get("op") or "")
    if not op:
        return failed(
            "缺少目标算子名（op）——MFU 按 selected 候选过滤，不知道算子名"
            "无从过滤（派发参数带上 hotspots 的 selected 候选名）后重提",
            ERROR_CONTRACT,
        )
    round_no = int(params.get("round_no", context.task.round_no))
    output = Path(
        params.get("output")
        or deps.run_dir / f"round-{round_no}" / "e2e" / "op_mfu.json"
    )

    # 幂等：产物已在且可读出 mfu 键，重试不再重跑解析（msprof-analyze 幂等但
    # 多源逐个跑仍有分钟级开销；产物在＝上次已成功）
    if output.is_file():
        existing = _json_or_none_local(output)
        if isinstance(existing, dict) and "mfu" in existing:
            return succeeded(
                metrics={
                    "op": op,
                    "side": params.get("side"),
                    "samples": existing.get("samples"),
                    "mfu": existing.get("mfu"),
                    "skipped_existing": str(output),
                }
            )

    started_at = time.monotonic()
    interpreter = params.get("python") or _preflight_torch_npu_python(deps)
    analyze_cmd = _msprof_analyze_command(interpreter)
    timeout_sec = float(params.get("timeout_sec", 1800))

    per_source: list[dict[str, Any]] = []
    values: list[float] = []
    for raw in raw_dirs:
        raw_path = Path(str(raw))
        if not raw_path.is_dir():
            return failed(
                f"原始数据目录不存在：{raw_path}"
                "——先核对路径是否写对，或先跑采集与解析后重提",
                ERROR_CONTRACT,
            )
        # 前置自扫 db：服务侧 profiler 导出未含 Db 时 msprof-analyze 无从解析
        # （报错判失败会挡折算报告），先跳过该源并把原因记进 per_source
        dbs = sorted(
            raw_path.glob(
                "*_ascend_pt/ASCEND_PROFILER_OUTPUT/ascend_pytorch_profiler*.db"
            )
        )
        if not dbs:
            per_source.append(
                {
                    "source": raw_path.name,
                    "samples": 0,
                    "note": "ASCEND_PROFILER_OUTPUT 无 ascend_pytorch_profiler db"
                    "（服务侧 profiler 导出未含 Db 的形态）",
                }
            )
            continue
        analysis_dir = raw_path / "mfu_analysis"
        db = analysis_dir / "cluster_analysis_output" / "cluster_analysis.db"
        if not db.is_file():
            returncode, _, stderr = deps.scripts._executor(  # noqa: SLF001 - 工具链 CLI 非 skill 脚本
                analyze_cmd
                + [
                    "--agent",
                    "-m",
                    "operator_mfu",
                    "-d",
                    str(raw_path),
                    "-o",
                    str(analysis_dir),
                ],
                cwd=None,
                env=None,
                timeout=timeout_sec,
            )
            if returncode != 0:
                tail = (stderr or "").strip()[-400:]
                return failed(
                    f"算子 MFU 解析失败（{raw_path.name}）：{tail}"
                    "——先按 op-mfu-profiler 的「常见问题」核对 msprof-analyze 与"
                    " torch_npu 环境，再重试",
                    ERROR_SCRIPT,
                )
        rows = _operator_mfu_rows(db)
        matched = [
            row
            for row in rows
            if op.lower() in str(row.get("op_name") or "").lower()
        ]
        source_values = [
            float(row["mfu"])
            for row in matched
            if isinstance(row.get("mfu"), (int, float))
            and not isinstance(row.get("mfu"), bool)
        ]
        values.extend(source_values)
        per_source.append(
            {
                "source": raw_path.name,
                "samples": len(source_values),
                **({"mfu": round(statistics.median(source_values), 4)}
                   if source_values else {}),
                **({"note": "OperatorMFU 无匹配行（采集侧未开 FLOPs 打点的典型形态"
                            "——见 op-mfu-profiler 第 4 步前置确认）"}
                   if not matched else {}),
            }
        )

    if not values:
        # 零样本：成功零产物。落 JSON 反而会让 e2e_projection_report.py 的
        # ``if mfu_b or mfu_o``（判 dict 非空）渲染出「None → None (N/A)」行——
        # 量不到就整行缺席，诊断留 metrics
        return succeeded(
            metrics={
                "op": op,
                "side": params.get("side"),
                "samples": 0,
                "per_source": per_source,
                "elapsed_sec": round(time.monotonic() - started_at, 1),
            }
        )

    median = round(statistics.median(values), 4)
    payload = {
        "op": op,
        "mfu": median,
        "samples": len(values),
        "per_source": per_source,
        # 口径留痕：读的人要知道这个数是哪个工具哪条链路算出来的
        "source": "msprof-analyze operator_mfu（OperatorMFU 表按 op_name 子串匹配，全源合并取中位）",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    rel = output.relative_to(deps.run_dir).as_posix()
    return succeeded(
        artifacts=[artifact(rel, "op_mfu")],
        metrics={
            "op": op,
            "side": params.get("side"),
            "mfu": median,
            "samples": len(values),
            "per_source": per_source,
            "elapsed_sec": round(time.monotonic() - started_at, 1),
        },
        evidence=[{"path": rel, "fields": ["mfu", "samples", "per_source"]}],
    )


def validate(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """校验采集交付件与跨 rank 完备性。

    入：``context.task.params`` 需含 ``round_no``；支持 ``load``（只校验指定负载）、
    ``truncation_ratio``（判截断的信号比，缺省 :data:`TRUNCATED_SIGNAL_RATIO`）。
    出：成功时指标列出各负载的交付件完整情况与 rank 完备性块；任一负载缺件时判
    失败并指明缺失项。**截断不判失败**——截断 rank 摘出归因输入即可，齐整 rank
    的数据自足（30B 实锤：主结论由 rank0/rank1 撑起，不受截断影响），拦停整轮
    反而把可用数据一起葬送。

    本动作同样用于校验外部提供的现成采集结果——此时跳过基线与采集，直接进入归因。
    """
    params: dict[str, Any] = context.task.params
    round_no = int(params.get("round_no", context.task.round_no))
    profiling_dir = deps.run_dir / f"round-{round_no}" / "profiling"
    if params.get("deliverable_dir"):
        targets = [Path(params["deliverable_dir"])]
    elif not profiling_dir.is_dir():
        return failed(
            f"采集目录不存在：{profiling_dir}"
            "——先跑 profile.plan 与采集落盘，再重提校验",
            ERROR_CONTRACT,
        )
    else:
        targets = [p for p in sorted(profiling_dir.iterdir()) if p.is_dir()]

    try:
        ratio = float(params.get("truncation_ratio", TRUNCATED_SIGNAL_RATIO))
    except (TypeError, ValueError):
        ratio = TRUNCATED_SIGNAL_RATIO
    if not 0.0 < ratio < 1.0:
        ratio = TRUNCATED_SIGNAL_RATIO

    report: dict[str, Any] = {}
    missing: list[str] = []
    # 负载类型的权威依据是采集计划里的输入输出长度，不是目录名——目录名由用户
    # 在配置里自由命名，可能不含长度（如 prefill_2048 只有一个数字）
    lengths = plan_load_lengths(deps.run_dir, round_no)
    for target in targets:
        load_name = target.name
        in_len, out_len = lengths.get(load_name, (None, None))
        required = required_deliverables(
            load_name, input_len=in_len, output_len=out_len
        )
        output_dir = _find_profiler_output(target)
        if output_dir is None:
            report[target.name] = {"ok": False, "missing": list(required)}
            missing.append(f"{target.name}: 无 ASCEND_PROFILER_OUTPUT")
            continue
        absent = [name for name in required if not _nonempty(output_dir / name)]
        # 区分"解析未完成"与"解析完成但无算子级统计"：两者缺件表现相同，但处置
        # 完全不同——前者要重采或重解析，后者要加大采集窗口使窗口内有足够的算子
        # 执行记录。判据是解析完成标记与时间线产物是否齐备。
        parsed_ok = _nonempty(output_dir / "analyse.done") or _nonempty(
            output_dir / "trace_view.json"
        )
        report[target.name] = {
            "ok": not absent,
            "missing": absent,
            "parsed": parsed_ok,
            "present": sorted(p.name for p in output_dir.iterdir() if p.is_file()),
        }
        # 刀③ 刀D：TP 组跨 rank 完备性（截断假象前置拦截，见 _rank_completeness）
        completeness = _rank_completeness(target, ratio)
        if completeness is not None:
            report[target.name]["rank_completeness"] = completeness
        if absent:
            if parsed_ok:
                # 提示要分型：decode 型缺算子级统计可能是执行记录不足；而被判为
                # prefill 型的负载缺的是时间线级产物，加大窗口无用（真机验证：
                # 窗口 30s→170s 数据量不变），那是该重采
                hint = (
                    "（该负载按输入输出长度判为 decode 型，缺算子级统计通常是窗口内"
                    "执行记录不足，须加大 pressure_time 或 num_prompts）"
                    if required is DELIVERABLES
                    else "（解析已完成而时间线级产物仍缺失，须重采该负载）"
                )
                missing.append(
                    f"{target.name}: 解析已完成但缺 {'、'.join(absent)}{hint}"
                )
            else:
                missing.append(f"{target.name}: 缺 {'、'.join(absent)}（解析未完成）")

    if not report:
        return failed(
            "未找到任何采集负载目录"
            "——先跑采集生成负载目录，或用 deliverable_dir 带上外部采集结果重提",
            ERROR_CONTRACT,
        )
    if missing:
        return failed(
            "采集交付件不完整——" + "；".join(missing)
            + "——按所列缺失项补齐（重跑采集或加大窗口）后重提",
            ERROR_CONTRACT,
        )

    # 校验通过即写采集口径清单。它是 PR-1/PR-4/PR-5 的唯一输入，而此刻才是所有
    # 事实齐备的时点：窗口来自计划、交付件情况刚校验完、代码态在采集期间未变更
    # 已可确认。不在此写则该阶段的出口谓词永远无法满足。
    manifest_path = deps.run_dir / f"round-{round_no}" / "profile_manifest.json"
    manifest = {
        "round_no": round_no,
        "window_seconds": _manifest_window(deps, round_no),
        # 采集前后的代码态指纹一致则为真。采集期间不应发生代码变更——若变了，
        # 采到的数据对应的是哪一份实现就无法确定，归因结论也就失去依据。
        "code_state_matches": _code_state_matches(deps, params),
        "loads": report,
        "deliverables_by_load": {
            name: info.get("present", []) for name, info in report.items()
        },
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    rel = manifest_path.relative_to(deps.run_dir).as_posix()
    return succeeded(
        artifacts=[artifact(rel, "profile_manifest")],
        metrics={
            "loads": report,
            "window_seconds": manifest["window_seconds"],
            "code_state_matches": manifest["code_state_matches"],
        },
        evidence=[{"path": rel, "fields": ["window_seconds", "code_state_matches"]}],
    )


def _manifest_window(deps: ExecutorDeps, round_no: int) -> int | None:
    """入：``deps`` 共用依赖、``round_no`` 轮号。出：本轮采集的窗口时长。

    取自采集计划。各负载窗口可不同（per-load 配置），此处取其中最大者——门禁校验
    的是"是否落在合法区间"，而最大者越界即应拒绝。
    """
    path = deps.run_dir / f"round-{round_no}" / "profiling" / "plan.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    windows = [
        int(item["window_seconds"])
        for item in (data.get("loads") or [])
        if isinstance(item, dict) and item.get("window_seconds") is not None
    ]
    if windows:
        return max(windows)
    value = data.get("window_seconds")
    return int(value) if value is not None else None


def _code_state_matches(deps: ExecutorDeps, params: dict[str, Any]) -> bool:
    """入：``deps`` 共用依赖、``params`` 任务参数。出：采集所对应的代码态是否可信。

    与生效态记录比对：采集期间代码不应变更，否则采到的数据对应哪一份实现无法
    确定。``code_state`` 参数可显式给出当前指纹；缺省时取生效态记录，无记录则视为
    一致——首轮基线尚无生效态，此时代码态即当前工作区状态。
    """
    from tuner.state.effective import EffectiveState

    recorded = EffectiveState.read(deps.run_dir)
    if recorded is None:
        return True
    actual = params.get("code_state")
    if actual is None:
        return True
    expected = (recorded.source or {}).get("commit")
    return expected is None or str(actual) == str(expected)


def cleanup(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """清理较早轮次的采集原始数据。

    入：``context.task.params`` 需含 ``round_no``（当前轮号）；支持 ``keep_rounds``
    （保留最近几轮的原始数据，默认 2）。
    出：成功结果，指标列出已删除的目录与释放的空间。

    只删除原始数据目录，不触碰解析后的交付件与归一化产物——原始数据可由交付件
    替代用于复查，而交付件是归因结论的证据，须随 run 长期保留。
    """
    params: dict[str, Any] = context.task.params
    round_no = int(params.get("round_no", context.task.round_no))
    keep = int(params.get("keep_rounds", 2))
    cutoff = round_no - keep

    removed: list[str] = []
    freed = 0
    for round_dir in sorted(deps.run_dir.glob("round-*")):
        try:
            index = int(round_dir.name.split("-", 1)[1])
        except (IndexError, ValueError):
            continue
        if index > cutoff:
            continue
        for raw_dir in sorted(round_dir.glob("profiling/*/raw")):
            freed += _dir_size(raw_dir)
            shutil.rmtree(raw_dir, ignore_errors=True)
            removed.append(_relative(raw_dir, deps.run_dir))

    return succeeded(
        metrics={"removed": removed, "freed_mb": round(freed / 1024 / 1024, 1)}
    )


# ---------------------------------------------------------------- 内部


def _rank_completeness(load_dir: Path, ratio: float) -> dict[str, Any] | None:
    """入：``load_dir`` 负载目录（其下 ``raw/`` 里是各 rank 的 ``*_ascend_pt``）、
    ``ratio`` 判截断的信号比。出：rank 完备性块；rank 少于两个或量不出信号时 None。

    TP 组跨 rank 一致性核验（刀③ 刀D）。信号取法：

    - **计数优先**：``RANK_COUNT_FILES`` 序首个**全组齐备可读**的件，信号＝数据
      行数（不含表头）。行数对截断最敏感且免读文件内容。
    - **体积兜底**：任一 rank 计数件缺失/不可读即全组退产物体积比（rank 目录
      字节数）——比较基准必须组内统一，拿一家的行数比另一家的字节没有意义。

    信号低于组内最大者 ``ratio`` 倍的 rank 记 ``truncated``。截断 rank 的数据
    **不删**（复盘证据留盘上），只在归因输入面摘出（projection 按本块的
    ``truncated`` 名单过滤渲染）；齐整 rank 数据自足，拦停整轮反而葬送可用数据。
    """
    raw = load_dir / "raw"
    if not raw.is_dir():
        return None
    ranks = _ascend_pt_dirs(raw)
    if len(ranks) < 2:
        return None

    outputs = {rank.name: rank / "ASCEND_PROFILER_OUTPUT" for rank in ranks}
    for name in RANK_COUNT_FILES:
        counts = {
            rank_name: _csv_row_count(output / name)
            for rank_name, output in outputs.items()
        }
        if all(count is not None for count in counts.values()):
            return _completeness_block(f"{name}:rows", counts, ratio)
    volumes = {rank.name: _dir_size(rank) for rank in ranks}
    return _completeness_block("rank_volume_bytes", volumes, ratio)


def _completeness_block(
    basis: str, signals: dict[str, int], ratio: float
) -> dict[str, Any]:
    """入：``basis`` 信号口径名、``signals`` rank 名 -> 信号值、``ratio`` 判截断比。
    出：manifest 落档用的 rank 完备性块。

    截断判定与注记在此成形。注记只在真有截断时出生（差分纪律：新增字段只在
    有新事实时出现）；信号全量落档供复盘——截断 rank 的数据不删，判定依据
    （谁是多少、比的什么）必须可审计。
    """
    ordered = {name: signals[name] for name in sorted(signals)}
    maximum = max(ordered.values())
    truncated = [
        name for name, value in ordered.items() if value < ratio * maximum
    ]
    note = None
    if truncated:
        detail = "、".join(f"{name}={value:g}" for name, value in ordered.items())
        note = (
            f"跨 rank 信号分叉（{basis}：{detail}）——低于最大者 {ratio:g} 倍的 "
            f"{len(truncated)} 个 rank 记 truncated：TP allreduce 锁步下跨 rank "
            "前向数分叉物理上不可能，分叉即采集截断假象而非真实现象；截断 rank "
            "已摘出归因输入，其数据不得作为热点排行或计数叙述的依据"
        )
    return {
        "basis": basis,
        "signals": ordered,
        "truncated": truncated,
        "note": note,
    }


def _csv_row_count(path: Path) -> int | None:
    """入：``path`` CSV 文件。出：数据行数（不含表头）；不可读或无表头时为 None。

    只数行不解析内容——计数只作跨 rank 一致性信号，行数的语义（哪列是什么）
    与本用途无关。无表头（空/损坏件）返回 None：残件顶不出信号，交由体积兜底。
    """
    try:
        with path.open("r", encoding="utf-8", errors="replace", newline="") as stream:
            header = stream.readline()
            if not header.strip():
                return None
            return sum(1 for _ in stream)
    except OSError:
        return None


def _write_op_shape_summaries(targets: list[Path]) -> list[str]:
    """入：``targets`` 各 rank 的 ascend_pt 目录列表。出：新生成摘要表的 rank 名。

    逐 rank 生成（刀④ 刀E）：每个 rank 的输出目录一份摘要表——归因输入按 rank
    渲染（刀③ 截断摘出也在 rank 粒度），摘要与它 summarise 的明细同目录 colocate。
    """
    written: list[str] = []
    for target in targets:
        if _write_op_shape_summary(target / "ASCEND_PROFILER_OUTPUT"):
            written.append(target.name)
    return written


def _write_op_shape_summary(output_dir: Path) -> bool:
    """入：``output_dir`` 某 rank 的 ASCEND_PROFILER_OUTPUT。出：是否新生成了摘要表。

    读 ``operator_details.csv``（per-op×shape 明细，30B 实测 14.3MB），按
    (Name, Input Shapes) 聚合计数与 Device Total Duration，按总耗时降序取
    topN 写 :data:`OP_SHAPE_SUMMARY_NAME`（行数帽＋字节帽双约束）。

    幂等：非空摘要在场即跳过（重试不重算）；原料缺席（本刀之前的解析、或
    该工具链形态不产此件）静默跳过——此时 get_artifact 切片参数仍是通用兜底，
    解析动作不因摘要不可产而失败。列头按名匹配（「Device Total Duration」前缀
    锚定真机 30B 实测列名），列不在场同样静默跳过——不同 toolkit 版本列集有漂移。
    """
    summary = output_dir / OP_SHAPE_SUMMARY_NAME
    source = output_dir / "operator_details.csv"
    if not output_dir.is_dir() or _nonempty(summary) or not _nonempty(source):
        return False

    try:
        with source.open(
            "r", encoding="utf-8", errors="replace", newline=""
        ) as stream:
            reader = csv.DictReader(stream)
            names = reader.fieldnames or []
            if "Name" not in names:
                return False
            duration_key = next(
                (key for key in names if key and "Device Total Duration" in key),
                None,
            )
            if duration_key is None:
                # 耗时列不在场：按计数排的摘要会有误导性的 Share=0 与任意序
                # ——不产比产错好，切片参数仍是兜底
                return False
            # (Name, Input Shapes) -> [调用次数, 总耗时]
            groups: dict[tuple[str, str], list[float]] = {}
            for row in reader:
                key = (
                    (row.get("Name") or "").strip(),
                    (row.get("Input Shapes") or "").strip(),
                )
                duration = _duration_value(row.get(duration_key))
                bucket = groups.setdefault(key, [0.0, 0.0])
                bucket[0] += 1
                bucket[1] += duration
    except (OSError, csv.Error):
        return False

    total = sum(value[1] for value in groups.values())
    ordered = sorted(groups.items(), key=lambda item: item[1][1], reverse=True)
    lines = [
        _csv_row(
            "Name",
            "Input Shapes",
            "Count",
            "Device Total Duration(us)",
            "Share(%)",
            "Avg Duration(us)",
        )
    ]
    used = len(lines[0].encode("utf-8")) + 1
    for (name, shapes), (count, duration) in ordered[:OP_SHAPE_TOPN]:
        share = duration / total * 100 if total > 0 else 0.0
        average = duration / count if count else 0.0
        line = _csv_row(
            name, shapes, int(count), f"{duration:g}", f"{share:.3f}", f"{average:g}"
        )
        cost = len(line.encode("utf-8")) + 1
        if used + cost > OP_SHAPE_SUMMARY_BUDGET:
            break
        lines.append(line)
        used += cost
    try:
        # newline="" 关掉 Windows 换行翻译：\n→\r\n 会让实际字节超出已计的预算
        summary.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="")
    except OSError:
        return False
    return True


def _csv_row(*cells: object) -> str:
    """入：``cells`` 单元格值。出：一行 CSV 文本（不含换行）。

    经 csv 模块序列化——shape 串含逗号/引号时必须带引号转义，裸拼接会把一行
    拆成错列，读摘要的工具（与 AI）都会拿错 shape。
    """
    buffer = io.StringIO()
    csv.writer(buffer).writerow(cells)
    return buffer.getvalue().rstrip("\r\n")


def _duration_value(raw: Any) -> float:
    """入：``raw`` 耗时列的单元格值。出：浮点耗时；空/坏值按 0（残行不弃整表）。"""
    try:
        return float(str(raw).strip() or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _load_resolved(deps: ExecutorDeps) -> dict[str, Any] | None:
    """入：``deps`` 共用依赖。出：``baseline/resolved.json`` 的内容；不可读时为 None。"""
    path = deps.run_dir / "baseline" / "resolved.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _terminate(process: Any, *, timeout_sec: float) -> None:
    """入：``process`` 进程句柄、``timeout_sec`` 等待自然退出的时长。
    出：无。压测负载到点后会自行结束，超时未退出才强制终止。
    """
    try:
        process.wait(timeout=timeout_sec)
    except Exception:
        try:
            process.kill()
        except Exception:
            pass


def _preflight_torch_npu_python(deps: ExecutorDeps) -> str | None:
    """入：``deps`` 共用依赖。出：预检探明的 torch_npu 解释器；未探明时为 None。"""
    path = deps.run_dir / "baseline" / "preflight_report.json"
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    value = report.get("torch_npu_python") if isinstance(report, dict) else None
    return str(value) if value else None


def _profiler_output_dir(resolved: dict[str, Any]) -> str | None:
    """入：``resolved`` 已解析配置。出：服务侧 profiler 的落盘目录；无法确定时为 None。

    优先从 ``serve_command`` 的 ``--profiler-config`` JSON 中取 ``torch_profiler_dir``
    ——那是服务启动时实际生效的绝对路径。退而取顶层 ``profiler_output_dir``（可能
    是相对路径，按当前工作目录解析，与服务启动时的工作目录一致）。
    """
    command = resolved.get("serve_command")
    if isinstance(command, list):
        for index, item in enumerate(command):
            if str(item) != "--profiler-config" or index + 1 >= len(command):
                continue
            try:
                config = json.loads(str(command[index + 1]))
            except json.JSONDecodeError:
                break
            target = (
                config.get("torch_profiler_dir") if isinstance(config, dict) else None
            )
            if target:
                return str(target)
            break
    fallback = resolved.get("profiler_output_dir")
    return str(Path(str(fallback)).resolve()) if fallback else None


def _wait_for_new_dirs(
    parent: Path, before: set[str], *, timeout_sec: float
) -> list[Path]:
    """入：``parent`` 监视目录、``before`` 原有子目录名、``timeout_sec`` 等待上限。
    出：本次新出现的子目录列表；超时未出现时为空列表。

    返回全部而非其一：张量并行下每张卡各落一份 ``rank{N}_..._ascend_pt``，逐 rank
    都要解析。采集数据落盘滞后于停止请求，故需轮询；首次发现后再等一个间隔，让
    同批其余 rank 也落全。
    """
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if parent.is_dir():
            created = sorted(
                p for p in parent.iterdir() if p.is_dir() and p.name not in before
            )
            if created:
                time.sleep(2.0)
                return sorted(
                    p for p in parent.iterdir() if p.is_dir() and p.name not in before
                )
        time.sleep(1.0)
    return []


def _wait_for_new_dir(
    parent: Path, before: set[str], *, timeout_sec: float
) -> Path | None:
    """入：``parent`` 监视目录、``before`` 原有子目录名、``timeout_sec`` 等待上限。
    出：新出现的子目录；超时未出现时为 None。采集数据落盘滞后于停止请求，故需轮询。
    """
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if parent.is_dir():
            created = sorted(
                p for p in parent.iterdir() if p.is_dir() and p.name not in before
            )
            if created:
                return created[-1]
        time.sleep(1.0)
    return None


def _ascend_pt_dirs(root: Path) -> list[Path]:
    """入：``root`` 归档后的原始数据目录。出：其下的 ascend_pt 目录列表（按名排序）。

    目录名形如 ``rank{N}_{pid}_{时间戳}_ascend_pt``。若 ``root`` 自身即为一份
    ascend_pt（直接传入单份数据的情形），则返回它自己。
    """
    if root.name.endswith("_ascend_pt"):
        return [root]
    return sorted(
        p for p in root.iterdir() if p.is_dir() and p.name.endswith("_ascend_pt")
    )


def _find_profiler_output(root: Path) -> Path | None:
    """入：``root`` 采集目录。出：其下的 ``ASCEND_PROFILER_OUTPUT`` 目录；没有则为 None。

    解析产物的层级随 rank 数与采集方式变化，故递归查找而非假定固定深度。
    """
    if root.name == "ASCEND_PROFILER_OUTPUT" and root.is_dir():
        return root
    if not root.is_dir():
        return None
    found = sorted(root.rglob("ASCEND_PROFILER_OUTPUT"))
    return found[0] if found else None


def _operator_mfu_rows(db: Path) -> list[dict[str, Any]]:
    """入：``db`` msprof-analyze 产出的 ``cluster_analysis.db``。出：``OperatorMFU``
    表的行列表（字典形态）；库或表不可读时为空列表——不可读与空表同走「零样本」
    降级路径，不把工具形态差异变成任务失败。
    """
    try:
        # as_uri 给 file:///D:/… 规范形态：直接拼 str(db) 在 Windows 上是反斜杠
        # 路径，URI 解析不可靠（只读打开防解析过程写库）
        conn = sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)
    except sqlite3.Error:
        return []
    try:
        cursor = conn.execute("SELECT * FROM OperatorMFU")
        columns = [description[0] for description in cursor.description]
        return [dict(zip(columns, row)) for row in cursor.fetchall()]
    except sqlite3.Error:
        return []
    finally:
        conn.close()


def _msprof_analyze_command(interpreter: str | None) -> list[str]:
    """入：``interpreter`` 带 torch_npu 的解释器。出：msprof-analyze 的命令前缀。

    msprof-analyze 与 torch_npu 装在同一环境（op-mfu-profiler 前置即此假设），故
    优先取该解释器同目录下的 CLI——与 :func:`torch_npu_candidates` 的"可执行文件
    同目录必有配套解释器"同一手法，反向用之；取不到时回退 PATH 裸命令名。
    """
    if interpreter:
        sibling = Path(interpreter).parent / "msprof-analyze"
        if sibling.exists():
            return [str(sibling)]
    return ["msprof-analyze"]


def _json_or_none_local(path: Path) -> Any:
    """入：``path`` JSON 文件。出：解析结果；不可读或损坏时为 None。"""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _nonempty(path: Path) -> bool:
    """入：``path`` 文件路径。出：文件是否存在且非空。"""
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _dir_size(path: Path) -> int:
    """入：``path`` 目录。出：其下所有文件的字节数之和。"""
    total = 0
    for item in path.rglob("*"):
        try:
            if item.is_file():
                total += item.stat().st_size
        except OSError:
            continue
    return total


def _relative(path: Path, root: Path) -> str:
    """入：``path`` 目标路径、``root`` run 根目录。
    出：相对 run 目录的 POSIX 风格路径；不在其下时返回绝对路径。
    """
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def register(registry: Any, deps: ExecutorDeps) -> None:
    """入：``registry`` 执行器注册表、``deps`` 共用依赖。出：无（登记本模块的动作）。"""
    registry.register("profile.plan", lambda ctx: plan(ctx, deps))
    registry.register("profile.collect", lambda ctx: collect(ctx, deps))
    registry.register("profile.parse", lambda ctx: parse(ctx, deps))
    registry.register("profile.op_mfu", lambda ctx: op_mfu(ctx, deps))
    registry.register("profile.validate", lambda ctx: validate(ctx, deps))
    registry.register("profile.cleanup", lambda ctx: cleanup(ctx, deps))
