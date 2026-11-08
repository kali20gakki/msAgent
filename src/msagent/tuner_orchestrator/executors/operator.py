"""算子调优的执行器（OPERATOR_TUNING 阶段的确定性动作）。

包住 ``ops-performance-tuning`` 的四个脚本，一行不改地复用：

===================  ==========================================================
``op.baseline``      ``result_saver.py`` —— 落 scope 与不可变基线
``op.bound_analyze`` ``bound_analyzer.py`` —— Bound 初筛（结论由提案补证据）
``op.perf``          ``result_saver.py`` + ``delta_report.py`` —— 同口径 microbench
``op.delta_report``  ``delta_report.py`` —— 生成 ``comparison.md``
``op.stop_eval``     ``stop_condition_eval.py`` —— 停止准则判定
===================  ==========================================================

另有两个不包脚本的：``op.accuracy``（跑工程精度全集）与 ``op.critic``（同步调用
独立审查）。

**度量主权：精度与性能一律 internal-only。** 提案能决定改什么、怎么改，决定不了
自己跑一遍精度或性能——那两个数字一旦可由提议方产出，三道门禁就全是自证。这也是
``op.accuracy`` / ``op.perf`` 不在可提案清单里的原因。

**critic 是同步调用，不走 intent 通道。** 走通道意味着 operator 可能伪造提交来自我
批准，而同步调用的排他性由构造保证：只有协调器能打开那条调用通道。拿不到结论时
按 ``reject`` 处理——默认不合入，而不是默认合入。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

from msagent.tuner_orchestrator.executors.base import (
    ERROR_BUILD,
    ERROR_CONTRACT,
    ERROR_ENVIRONMENT,
    ERROR_SCRIPT,
    ExecutorDeps,
    artifact,
    failed,
    succeeded,
)
from msagent.tuner_orchestrator.phases import op_machine as om
from msagent.tuner_orchestrator.state.schema import CRITIC_VERDICT_VALUES
from msagent.tuner_orchestrator.tasks.model import RunnerContext, TaskResult

__all__ = [
    "CRITIC_VERDICTS",
    "accuracy",
    "baseline",
    "bound_analyze",
    "caller_scan",
    "caller_scan_filename",
    "msopprof",
    "msopprof_argv",
    "msopprof_output_target",
    "critic",
    "delta_report",
    "perf",
    "register",
    "stop_eval",
]

OPS_SKILL = "ops-performance-tuning"

# 调用方反查的扫描护栏（⑥d）：黑名单目录里没有调用方（版本控制、字节码缓存、
# 依赖树），单文件大小、文件数与命中数都有上限——清单是判读用的样本，不是全量
# 镜像；文件名按搜索词哈希隔离（见 ``caller_scan_filename``）
_CALLER_SCAN_SKIP_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "__pycache__",
        "node_modules",
        ".venv",
        "venv",
        ".tox",
        ".mypy_cache",
        ".pytest_cache",
    }
)
_CALLER_SCAN_MAX_FILE_BYTES = 2_000_000
_CALLER_SCAN_MAX_FILES = 20_000
_CALLER_SCAN_MAX_MATCHES = 200
_CALLER_SCAN_MAX_LINE_CHARS = 400

# 审查结论词表，真同源自 schema（``redirect`` 带改进方向回迭代）。此前五处
# 手抄四处缺 redirect——op_machine 的 redirect 分支（回炉补证不烧候选）在全链
# 产不出这个词，「补齐后重审」的承诺机制上不可达（真机 1.95 round 2 误杀）
CRITIC_VERDICTS = CRITIC_VERDICT_VALUES

# 审查调用的默认超时。None＝不设（11-07 候裁⑤裁定「和skill保持一致」：skill 线
# 评审在 agent 会话内完成、无机器超时——对账件 docs/tuner/orchestrator_vs_skill_audit.md
# §3.5；且超时烧候选与收口守卫「账不齐不烧候选」哲学相逆）。任务参数显式
# ``timeout_sec``（或本常量设回秒数）即恢复：显式要了超时才按超时办——超时按
# reject 并标 ``timed_out`` 留痕的语义不变。
CRITIC_TIMEOUT_SEC: float | None = None

# ``result_saver.py`` 的 ``--mode`` 词表。**它不是计时方法**：计时方法是
# ``--timing-method``（event / sim / msprof / …），而 mode 说的是跑在板上还是仿真。
# 这两个此前被我混成一个，于是执行器恒传 ``--mode event``，而脚本只收 board|sim ——
# 本机用真实脚本一跑就报 invalid choice，而真机上它会是算子调优的第一个任务即失败。
RUN_MODES = ("board", "sim")

# ``--timing-method`` 的词表，同样取自脚本声明。**``npu_event`` 不在其中**——我把它
# 当默认值写进了 scope，于是复测时 result_saver 报 invalid choice。这是同一家族的
# 第三个取值错误（前两个是 ``--mode event``、停止准则脚本的 delta_pct 符号）：
# **词表写在别人的代码里，而我按印象填**。探针一跑就报出来，不需要卡。
TIMING_METHODS = ("event", "sim", "msprof", "msprof_task_duration", "profiler_summary")

# 从基准命令输出里取耗时的两种读法。**必须二选一给出**：不同工程的 harness 输出格式
# 不同，控制面不猜。
TIMING_READERS = ("timing_regex", "timing_json_field")

# ``--soc`` 的词表，同样取自脚本声明（help 写着 a2/a3/a5）。收的是**代际串**：
# 型号串（如 Ascend910B3）推不出代际——收下它不会报错，只会把结果静默记到错的
# 代际名下，而代际决定这些数字能和什么比。真机 27B 的 attempt-3 提案给的正是
# 型号串：即便落库修好，词表不拦它还是会一路绿着进档案
SOC_GENERATIONS = ("a2", "a3", "a5")

# 耗时兜底解析只看输出尾部这一窗口：从末尾起的解析尝试最坏 O(n²)，而字段所在的
# 总结文档在命令的末尾——命令再长，最后一步才是解析脚本
TIMING_JSON_WINDOW = 256 * 1024

# 基准命令非零退出时 ``_measure`` 说明的固定前缀。``baseline`` 据它把"命令跑不动"
# （ERROR_BUILD——换次候选的依据）与"命令跑完但读不出数"（ERROR_CONTRACT——提案
# 的读法问题，重提可救）分开。改这句文案须同步 baseline 的分流判据
BENCH_EXIT_FAILED = "基准命令失败（exit "

# aisbench 生态的运行时失败签名（真机 27B 两发假 pass 逐字同款的残骸）：
# warmup 全灭的 Traceback 带 ``AISBenchRuntimeError`` 与 ``warmup failed``，
# 外壳错误行带 ``ERR99999``——而退出码照样 0、收尾总结行照样打（plan 冻结的
# accuracy_regex 若取了那条总结行，双判据被同一个两态都打的标记击穿）。控制面
# 不猜成功读法（accuracy_regex 给了才用），但失败签名是实证过的固定字符串，
# 内置不算臆造：任一在场即"测试没跑成"，failed 不落精度结论，优先于一切
# 成功判据。子串匹配足够——没有元字符
ACCURACY_FAIL_SIGNATURES = (
    "AISBenchRuntimeError",
    "warmup failed",
    "ERR99999",
)


def _timing_method(value: Any) -> str:
    """入：``value`` 调用方给的计时方法。出：词表内的取值；不合法时回落 ``event``。

    回落而非报错：计时方法填错不影响测量本身（耗时是基准命令测出来的），只影响
    档案里那一栏的标注。而**在落 scope 时纠正**比在复测时报错好——后者发生在基线
    已经建完之后。
    """
    text = str(value or "").strip()
    return text if text in TIMING_METHODS else "event"


def _work_dir(deps: ExecutorDeps, params: dict[str, Any]) -> str | None:
    """把 ``params`` 里的 ``cwd`` 归一成子进程可用的绝对路径。

    入：``deps``、``params``（``cwd`` 可缺省）。出：绝对路径字符串；未给为
    None（子进程沿用当前目录）。**目录不存在时一律抛** :class:`ValueError`
    ——相对与绝对同一待遇。绝对路径原样交还（不重排分隔符：字符串怎么来
    的就怎么交给子进程），但存在性与相对路径同责：``cwd`` 的上游全数是
    ``plan.json`` 的 ``work_dir`` 透传（机器派发与 run_test 触发都原样透传），
    校验它＝校验提案的引用，拦下的是 plan 的引用错。此前绝对路径走「由子
    进程自己的报错说话」——27B 真机五连败（0032-0038）证伪了这条：子进程的
    ``FileNotFoundError`` 落进派发层 crash 兜转，三条路全死（``crash`` 不走
    ``op_plan_refused``、进不了量具连败账、kind 桶烧三笔熔断停泊），resume
    只重演「起服五分钟＋同参秒败」。消费边界抛出的 :class:`ValueError`
    三处消费面（基准/采集/精度）都转契约失败——有人话可读、agent 可自纠。

    "绝对"的判定认两种形态：本机绝对（带盘符），以及**POSIX 绝对（以 ``/``
    开头）**——运行目标是 Linux 机器，``/work/…`` 是调用方的绝对事实；而在
    Windows 开发机上 ``Path('/work/…').is_absolute()`` 为假，不认它会把
    一条绝对路径当 run 目录相对路径归一掉。

    ``cwd`` 的上游是 ``plan.json`` 的 ``work_dir``（机器派发与 run_test 触发都
    原样透传），而 plan 里的路径按产物约定（``ARTIFACT_TYPES`` 同款）写**相对
    run 目录**是合法形态——27B 真机 run（r001-op.baseline 三连崩）即死于此：
    相对 ``'round-1/tuning'`` 被 subprocess 按 resume 进程的当前目录解析，
    ``Errno 2`` 后 crash 转阻塞，而重派同参数必然再炸。归一放在消费边界而
    不在提案门禁：相对路径是控制面自己的口径，解析就是控制面的责任；且
    mid-run 的 run 不必重提案即解锁。相对路径解析落空按契约失败报人话，
    不再让它变成 crash——crash 类失败要重试三次才阻塞，而路径错误不是
    重试可恢复的。
    """
    cwd = str(params.get("cwd") or "").strip()
    if not cwd:
        return None
    if Path(cwd).is_absolute() or cwd.startswith("/"):
        # 原样交还，不重排分隔符：字符串怎么来的就怎么交给子进程——但存在性
        # 与相对路径同责（见 docstring：「由子进程自己的报错说话」＝crash 兜转死循环）
        if not Path(cwd).is_dir():
            raise ValueError(
                f"工作目录不存在：{cwd}（cwd 原文为绝对路径）"
                "——核对 op.plan 的 work_dir 与现场目录"
            )
        return cwd
    path = Path(deps.run_dir) / cwd
    if not path.is_dir():
        raise ValueError(
            f"工作目录不存在：{path}（cwd 原文 {cwd!r}，已按 run 目录解析）"
            "——核对 op.plan 的 work_dir 与现场目录"
        )
    return str(path)


def _measure(
    deps: ExecutorDeps,
    params: dict[str, Any],
    *,
    log_path: Path,
    env_extra: dict[str, str] | None = None,
) -> tuple[float | None, str]:
    """跑一次工程自带的基准命令并读出耗时。

    入：``deps``、``params``（需含 ``benchmark_command`` 与 ``timing_regex`` 或
    ``timing_json_field``；支持 ``cwd``、``timeout_sec``）、``log_path`` 日志落点、
    ``env_extra`` 追加注入的环境变量（预量重建环给测量子进程前置的算子包路径，
    见 :func:`_device_env` 的合并语义；基线与无重建测量不传）。
    出：``(耗时微秒, 说明)``；读不到时耗时为 None。

    **为什么测量这一步要有命令而不是调 skill 脚本**：``result_saver.py`` 的文档第一行
    写着"结果文件落盘工具"，它的 ``--kernel-avg-us`` 是必填入参——**它不测量，只记录**。
    真正的测量按 SKILL.md 是工程自带 benchmark，或在设备上给工程副本补 aclrtEvent
    计时 harness。此前本模块把它当成"跑一次基准测试"的脚本来调，是设计前提错了。

    **度量主权不变**：命令由提案给（harness 是项目特有的，与精度命令同理），而
    **执行权仍在控制面**——提案不能自己跑一遍然后把数字报上来。
    """
    command = params.get("benchmark_command")
    if not command:
        return None, (
            "缺少基准命令——result_saver 只记录不测量，耗时须由工程自带 benchmark "
            "或设备上的计时 harness 测出。命令由提案给（op.plan 的 benchmark_command）"
        )
    reader = {key: params.get(key) for key in TIMING_READERS if params.get(key)}
    if not reader:
        return None, (
            "缺少耗时读法——不同工程的 harness 输出格式不同，控制面不猜。"
            f"给 {' 或 '.join(TIMING_READERS)} 之一（前者取第一个捕获组）"
        )

    try:
        # 相对 work_dir 按 run 目录归一（``_work_dir`` 的教训记录）：子进程只认
        # 绝对路径；也为了让下面的 import 交叉验证探对目录
        params = {**params, "cwd": _work_dir(deps, params)}
    except ValueError as exc:
        return None, str(exc)

    if isinstance(command, str):
        # 提案的天然形态是一条 shell 命令行（含 && 与 $VAR，须过 shell 解释）。
        # 直接迭代字符串会把每个字符当一项 argv——真机上程序名成了 'b'，
        # FileNotFoundError 连崩三次转阻塞（elapsed 0.0s，异常在写日志前抛出）。
        # 列表形态是现成 argv，原样执行
        pin = _foreign_card_pin(command, params)
        if pin:
            return None, (
                f"基准命令把可见卡钉在 {pin}，而本 run 分到的是 "
                f"{params.get('npu_devices')}——提案不得复述卡号，卡由控制面按 run "
                "配置注入。跑在分配外的卡上挤的是别人的任务，而且那份计时数也不可"
                "信（别人的负载在同一张卡上）；去掉 ASCEND_RT_VISIBLE_DEVICES 前缀重提"
            )
        argv = ["bash", "-c", command]
    else:
        argv = [str(item) for item in command]
    # **交叉验证：这次测量 import 到的实现，必须就是要改的那棵树。** 部署侧那台机上
    # vllm-ascend 是 editable 安装且 ``import`` 直接解析到工程仓——这本来是对的；但
    # editable 的实现方式（finder）换过、路径配错过、副本装过，任何一种都会让改动落
    # 在不被 import 的那一份上。那种情形的表现是**性能毫无变化**，而"优化无效"是
    # 调优里的常态，不会有任何门禁觉得异常——能抓它的只有交叉验证两个本该一致的
    # 来源。探不出（解释器取不到、模块导入不了）就放行：测量命令自己会报它该报的。
    mismatch = _import_mismatch(deps, params)
    if mismatch:
        return None, mismatch
    returncode, out, err = deps.scripts._executor(  # noqa: SLF001 - 工程自带命令
        argv,
        cwd=params.get("cwd"),
        env=_device_env(params, env_extra),
        timeout=int(params.get("timeout_sec", 1800)),
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(
        f"$ {' '.join(argv)}\n[exit {returncode}]\n{out}\n--- stderr ---\n{err}\n",
        encoding="utf-8",
    )
    if returncode != 0:
        return None, f"{BENCH_EXIT_FAILED}{returncode}）：{(err or out or '')[-400:]}"
    return _read_timing(out, params)


def _last_json_field(output: str, field: str) -> float | None:
    """出：输出里最后一个 JSON 对象中该字段的数值；找不到为 None。

    从文本末尾向前找 ``{``，在每个位置用 ``raw_decode`` 解析——它只取第一个完整
    文档、不管后面跟什么，故文档后的杂音（进度行、echo）不碍事；解析不出的位置
    （截断的、字符串值里的花括号）自然跳过。与逐行扫描同一语义：**靠后的数据先赢**。
    """
    decoder = json.JSONDecoder()
    window = output[-TIMING_JSON_WINDOW:]
    for start in range(len(window) - 1, -1, -1):
        if window[start] != "{":
            continue
        try:
            data, _end = decoder.raw_decode(window[start:])
        except ValueError:
            continue
        if not isinstance(data, dict):
            continue
        value = data.get(field)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


def _read_timing(output: str, params: dict[str, Any]) -> tuple[float | None, str]:
    """入：``output`` 基准命令的标准输出、``params``。出：``(耗时微秒, 说明)``。

    ``timing_json_field`` 认两种形态：单行 JSON（逐行扫描，靠后的行先赢）与
    **完整的 JSON 文档**（多行 pretty 打印，兜底解析）。"cat 出来必须是单行"是
    一条只存在于消费方的隐含契约——提案侧没法预知，真机上 parse_aisbench_result.py
    落的就是 indent=2 的 pretty JSON，字段在、值在、没有一行是完整文档。

    **读不出来就是读不出来**，不退而求其次猜一个数——一个猜来的基线会让后面每一轮的
    收益都算在错的基准上，而那个错不会报出来。
    """
    field = params.get("timing_json_field")
    if field:
        for line in reversed(output.splitlines()):
            try:
                data = json.loads(line)
            except (ValueError, TypeError):
                continue
            value = data.get(str(field)) if isinstance(data, dict) else None
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return float(value), f"取自 JSON 字段 {field}"
        # 逐行找不到再按完整文档兜底：不是猜数——仍只认按名字取到的数值字段
        fallback = _last_json_field(output, str(field))
        if fallback is not None:
            return fallback, f"取自 JSON 文档字段 {field}"
        return None, f"输出里没有含字段 {field} 的 JSON 行或 JSON 文档"

    pattern = str(params.get("timing_regex"))
    try:
        match = re.search(pattern, output)
    except re.error as exc:
        return None, f"耗时正则不合法：{exc}"
    if match is None or not match.groups():
        return None, f"耗时正则 {pattern!r} 未匹配到带捕获组的内容"
    try:
        return float(match.group(1)), f"取自正则 {pattern!r}"
    except ValueError:
        return None, f"耗时正则捕获到的不是数值：{match.group(1)!r}"


def _record_result(
    deps: ExecutorDeps,
    params: dict[str, Any],
    *,
    variant: str,
    output_dir: Path,
    kernel_avg_us: float,
    precision: str,
    log_path: Path,
) -> Any:
    """把测出来的数字按 skill 契约落盘（调 ``result_saver.py``）。

    入：``variant`` 变体名、``output_dir`` 落点、``kernel_avg_us`` 耗时、
    ``precision`` 精度结论（pass/fail）。出：脚本执行结果。

    必填项按脚本的实际声明给齐：``--op --variant --mode --soc --precision
    --kernel-avg-us --output``。此前漏了后三项而且 ``--mode`` 传了词表外的值。
    """
    mode = str(params.get("mode") or "board")
    if mode not in RUN_MODES:
        mode = "board"
    soc = str(params.get("soc") or "").strip()
    if not soc:
        # **不传空串糊过去。** result_saver 的 --soc 是必填项，传 "" 它收得下，然后
        # 把一条没有代际的结果记进档案——而代际决定了这些数字能和什么比。
        # 型号串推不出代际（910B4 属于哪一代不能从串里看出），故宁可拦住。
        raise ValueError(
            "缺少芯片代际（soc）：result_saver 要它且推不出来——"
            "在 e2e_config.yaml 配 soc，或由提案给出并说明依据"
        )
    if params.get("timing_method") is not None:
        # 词表住在 result_saver 的参数声明里，而 plan 的 timing_method 是自由文本
        # （agent 写说明性描述合法，schema 不收枚举）——映射表原文直传等于把枚举
        # 校验交给运气，真机 op.baseline-0056 即死于此：说明文字一路传到 invalid
        # choice，基线任务 script_failed。与 --mode 同款在边界归一；scope 落盘侧
        # 走同一个 _timing_method，两边自此同源。None 保持省略（脚本默认即 event）。
        params = {**params, "timing_method": _timing_method(params["timing_method"])}
    args = [
        "--op",
        str(params["op"]),
        "--variant",
        variant,
        "--mode",
        mode,
        "--soc",
        soc,
        "--precision",
        precision,
        "--kernel-avg-us",
        f"{kernel_avg_us:.4f}",
        "--output",
        str(output_dir),
    ]
    for key, flag in (
        ("timing_method", "--timing-method"),
        ("shape", "--shape"),
        ("dtype", "--dtype"),
        ("warmup", "--warmup"),
        ("repeat", "--repeat"),
        ("repo_commit", "--repo-commit"),
        ("cann_version", "--cann-version"),
        ("device_id", "--device-id"),
    ):
        if params.get(key) is not None:
            args += [flag, str(params[key])]
    return deps.scripts.run(
        OPS_SKILL,
        "result_saver.py",
        args,
        timeout_sec=params.get("timeout_sec", 600),
        log_path=log_path,
    )


# 可见卡的环境变量名。本 run 分到哪几张卡是**配置解析的产出**，不是提案能决定的。
NPU_VISIBLE_ENV = "ASCEND_RT_VISIBLE_DEVICES"


def _device_env(
    params: dict[str, Any], env_extra: dict[str, str] | None = None
) -> dict[str, str] | None:
    """入：``params`` 动作参数（取 ``npu_devices``）、``env_extra`` 追加注入的变量。
    出：完整的环境变量表；无则 None。

    **这一条关系到别人的卡。** 共享机上同时跑着别的 run 与别人的任务，而本模块此前
    三处执行外部命令都传 ``env=None`` ——继承父环境，于是一条贪婪抓卡的 benchmark
    会撞到别人正在用的卡上。与 ``cwd`` 那条同理：产出方给的事实比让提案复述可靠，
    而这一条的后果不是"命令失败"，是**别人的任务被挤掉**。

    **返回的是完整环境表而不是增量。** 第一版只返回 ``{可见卡变量: 值}`` 一个键，
    而下游 ``subprocess.run(env=...)`` 的语义是**整体替换**——于是给 ``npu_devices``
    的效果不是"追加一个变量"，而是让基准命令在一个只剩一个变量的空环境里跑：没有
    PATH、没有 ``LD_LIBRARY_PATH``、没有 CANN 的任何东西。**文档写"追加"而接线做
    "替换"，两处各看各的都对，合起来是错的**——这就是"契约写了要什么、没写怎么给"
    在环境变量上的形状。返回 None 时不变：继承父环境。

    ``env_extra`` 是预量重建环（刀8）的注入面：隔离安装的算子包路径
    （``ASCEND_CUSTOM_OPP_PATH`` / ``LD_LIBRARY_PATH`` 前置）只该作用于测量子进程。
    语义上它是与可见卡同层的控制面注入——但**可见卡的教训在这里反向重演**：既然
    ``env=`` 是整体替换，"无卡分配就返回 None（继承）"与"有注入就该带上完整环境"
    不能再各走各的——带注入而无卡分配时必须构出完整表，否则注入会随 None 被静默
    丢弃，测量读的还是旧栈。两个入参都缺席才返回 None。

    部署侧在启动壳里手工导出过这个变量兜住；那是对的应急手段，但不该是长期依赖——
    壳里导的值与控制面知道的值是两个事实源，而不一致时没人会发现。
    """
    devices = str(params.get("npu_devices") or "").strip()
    if not devices and not env_extra:
        return None
    import os

    table = dict(os.environ)
    if devices:
        table[NPU_VISIBLE_ENV] = devices
    for key, value in (env_extra or {}).items():
        table[key] = value
    return table


# 字符串命令里钉可见卡的形态：``VAR=value`` 赋值（前缀、``export`` 后、``&&`` 之后
# 的任意位置都算）。列表形态不查——execve 不解释 argv 里的 ``VAR=``，它只会把整串
# 当程序名报 FileNotFoundError，钉不进去。
_CARD_PIN_RE = re.compile(rf"\b{NPU_VISIBLE_ENV}=(\S+)")


def _foreign_card_pin(command: str, params: dict[str, Any]) -> str | None:
    """字符串命令钉的可见卡是否落在 run 分配之外；在外返回钉的值（同文件三处共用）。

    ``VAR=value cmd`` 是 shell 的逐命令赋值，会盖掉继承的环境——``_device_env``
    注入的 run 分配卡被提案复述的卡号顶掉，命令就跑在分配外的卡上（后果见
    NPU_VISIBLE_ENV 注释：不是我们失败，是别人的任务被挤掉）。**拦下而不静默
    改写**：改写把分歧藏起来，下一次提案还会带；说清了，提案去掉前缀即可——
    卡由控制面按 run 配置注入。钉在分配之内（多卡 run 里选一张）不拦：那是提案
    在分配范围内的选择。配置没解析出卡号时不判：没有事实可对照。
    """
    allocation = str(params.get("npu_devices") or "").strip()
    if not allocation:
        return None
    allowed = {card.strip() for card in allocation.split(",") if card.strip()}
    for pin in _CARD_PIN_RE.findall(command):
        pinned = {card.strip() for card in pin.split(",") if card.strip()}
        if pinned - allowed:
            return pin
    return None


def _import_mismatch(deps: ExecutorDeps, params: dict[str, Any]) -> str | None:
    """核对基准命令将 import 到的包与要改的树是否同一份。

    入：``deps``、``params``（取 ``cwd``——要改的树；``npu_devices``）。出：不一致
    的说明；一致或探不出时为 None。

    包名从工程仓根的名字推（``vllm-ascend`` → ``vllm_ascend``）：全包已经以
    ``vllm_ascend_root`` 这个键与该工程耦合，这不是新引入的耦合。解释器取配置解析
    的 ``torch_npu_python``——测量要跑在带 torch_npu 的那份上，与服务的运行时一致。

    **只在两边都探得到、且确实指向不同目录时报**。探不出（解释器不在、模块导入
    失败、输出不认）就返回 None：那条路的失败归基准命令自己去报，本检查的职责只是
    拦"两份都对、各说各话"的情形——那才是没有任何一方会报错的。
    """
    import json
    from pathlib import Path as _P

    tree = str(params.get("cwd") or "").strip()
    if not tree:
        return None
    try:
        resolved = json.loads(
            (deps.run_dir / "baseline" / "resolved.json").read_text(encoding="utf-8")
        )
        if not isinstance(resolved, dict):
            return None
    except (OSError, ValueError):
        return None
    python = str(resolved.get("torch_npu_python") or "").strip()
    root = str(resolved.get("vllm_ascend_root") or "").strip()
    if not python or not root:
        return None
    module = _P(root).name.replace("-", "_")
    if not module:
        return None

    probe = (
        f"import {module}; print(getattr({module}, '__file__', ''))"
    )
    returncode, out, _err = deps.scripts._executor(  # noqa: SLF001 - 只读探测
        [python, "-c", probe],
        cwd=tree,
        env=_device_env(params),
        timeout=60,
    )
    if returncode != 0:
        return None
    imported = str(out or "").strip().splitlines()[-1] if out else ""
    if not imported:
        return None
    # 包目录（…/vllm-ascend/vllm_ascend）的上一级才是工程仓根
    package_root = _P(imported).resolve().parent.parent
    if package_root == _P(root).resolve():
        return None
    if package_root == _P(tree).resolve():
        # cwd 与 resolved 的根不是同一个，但 import 恰好落在 cwd 上：以实际为准，
        # 顺带把 resolved 里的路径问题暴露出来（那会让别处也走错树）
        return (
            f"配置解析的工程仓根是 {root}，而基准命令要在 {tree} 里跑、import 也"
            f"解析到那里——两处不一致，改 baseline/resolved.json 前不要继续测"
        )
    return (
        f"改动会落在 {tree}，而基准命令 import 到的实现来自 {package_root}"
        f"（{module} 的 __file__ 在 {imported}）。改动落在不被 import 的那一份上，"
        "测出来必然是「这个优化无效」——而那是调优里的常态，不会有任何门禁觉得"
        "异常。先对齐两处（editable 安装指向或工程仓根配置）再测"
    )


def _tuning_dir(deps: ExecutorDeps, params: dict[str, Any]) -> Path | None:
    """入：``deps`` 共用依赖、``params`` 动作参数（需含 ``round_no`` 与 ``op``）。
    出：该算子的产物目录；缺算子名时为 None。
    """
    op = str(params.get("op") or "")
    if not op:
        return None
    round_no = int(params.get("round_no", 1))
    return deps.run_dir / f"round-{round_no}" / "tuning" / op


def baseline(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """建立算子的不可变基线并落 scope。

    入：``context.task.params`` 需含 ``op``、``shapes_topn``（**来自归因交接的实际
    调用值**）；支持 ``soc``、``dsl``、``warmup``、``repeat``、``round_no``。
    出：成功时产物为 ``tuning/<op>/scope.json`` 与 ``tuning/<op>/baseline/``。

    **shape 清单必填且必须非空。** 基线、采集与精度套三处同用这一组目标用例，
    用 smoke shape 建的基线会让后面三处全错——而错得一致，不会有任何一步报错。
    """
    params: dict[str, Any] = context.task.params
    base = _tuning_dir(deps, params)
    if base is None:
        return failed(
            "缺少算子名，无法定位调优产物目录——提案里带上 op 后重提",
            ERROR_CONTRACT,
        )

    shapes = params.get("shapes_topn")
    if not shapes:
        return failed(
            "缺少实际调用 shape/dtype 清单——基线、采集与精度套三处同用它，"
            "禁止 smoke shape 替代——提案里带上 shapes_topn（归因交接的实际调用值）"
            "后重提",
            ERROR_CONTRACT,
        )

    # 收益方向的词表外取值在这里拦，不静默取默认：方向错了基线照样建得起来，之后
    # 收益判定、停止准则、对比报告的符号整个颠倒，且每一步都不报错
    direction = params.get("timing_direction")
    if direction is not None and direction not in ("lower", "higher"):
        return failed(
            "timing_direction 只认 lower（读数越小越好，如耗时）或 higher（越大"
            "越好，如吞吐/带宽），收到的是 {direction!r}——它决定收益的符号口径，"
            "不敢替提案默认——把 timing_direction 改成 lower 或 higher 后重提",
            ERROR_CONTRACT,
        )

    # 芯片代际赶在测量之前拦（词表与缺失两层）：result_saver 的 --soc 必填，缺了或
    # 错了这次任务都到不了落盘。原先缺参要等基准测完才在 _record_result 拒——真机
    # 27B 每个缺 soc 的 attempt 都白烧一遍基准测量（一轮 81.83s）；词表外的值（型号
    # 串）则更糟：一路绿着记进档案。_record_result 的缺失拦收仍保留——op.perf 从
    # scope 读回 soc，scope 缺席时它兜底
    soc = str(params.get("soc") or "").strip()
    if soc and soc not in SOC_GENERATIONS:
        return failed(
            f"soc 只认代际串 {'/'.join(SOC_GENERATIONS)}，收到的是 {soc!r}——型号串"
            "推不出代际，记档会静默落在错的代际名下。对照同场既有 run 的"
            " resolved.json/plan.json 里记的值，或经 op.plan 提案给出并附 soc_basis"
            "依据",
            ERROR_CONTRACT,
        )
    if not soc:
        return failed(
            "缺少芯片代际（soc）：result_saver 要它且推不出来——"
            "在 e2e_config.yaml 配 soc，或由提案给出并说明依据",
            ERROR_CONTRACT,
        )

    scope = {
        "op": params["op"],
        "dsl": params.get("dsl"),
        "soc": params.get("soc"),
        "shapes_topn": shapes,
        "timing": {
            # 默认 event（设备 event 计时，脚本里标注为首选）。词表外的取值在落
            # scope 时就纠正，免得复测那一步才报错——那时基线已经建完了
            "method": _timing_method(params.get("timing_method")),
            "warmup": params.get("warmup"),
            "repeat": params.get("repeat"),
        },
        # 基准命令与耗时读法一并冻结进 scope：**复测必须与基线同口径**，而"用哪条
        # 命令测的"正是口径的一部分。op.perf 从这里读回，不由调用方另给。
        "benchmark_command": params.get("benchmark_command"),
        "timing_regex": params.get("timing_regex"),
        "timing_json_field": params.get("timing_json_field"),
        # 收益方向是口径的第三条腿：读数本身不带"大小等于好"的信息，收益计算
        # （timing_delta）、停止准则（goal.direction）与对比报告全按它定符号。
        # 缺省 lower——耗时类是常态；词表外的值上面已拦
        "timing_direction": direction or "lower",
        # 参考对齐命令（刀8 Step 2）：kernel/C++ 轮测量前数值门的口径，与基准
        # 命令同一条纪律——由提案给、随基线冻进 scope、复测与两腿都读回这一份。
        # 换它＝换口径（协调器的基线口径过期检查含此键，自动拨回重测基线）
        "align_command": params.get("align_command"),
        # 生效门两键（11-04 批）：生效判据（{artifact, check}——探针核对测量进程
        # 加载账的申报面）与编译目标（build.sh --ops 的实参，编辑落 common 代码而
        # 热点算子名换算不出编译目标时显式申报，缺省回落热点算子名）。与对齐命令
        # 同一条纪律：随基线冻进 scope、复测读回这一份、换它＝换口径（过期检查含
        # 两键）
        "compile_target": params.get("compile_target"),
        "effectiveness": params.get("effectiveness"),
        "cwd": params.get("cwd"),
        "mode": params.get("mode") or "board",
        "source_path": params.get("source_path"),
        "round_no": int(params.get("round_no", 1)),
    }
    base.mkdir(parents=True, exist_ok=True)

    # **基线量的是未改动的实现，量之前先验树——每棵可能承载编辑的树都验。**
    # 树上有已跟踪改动时量出来的是 edited vs edited，delta≈0 的假 no-gain 会把
    # 真能收的优化判死（真机 a15 即如此，当时靠人工手术回退后重测才拿到真基线）。
    # 算子 kernel 真身可在上游 vllm 仓（vllm_root 配了才验那棵）：编辑落上游时
    # 主树是干净的，只验主树会把带改动的实现当基线量——与 op.edit 的选树是
    # 同一双仓口径。口径拨回时控制面会先按 patch 记录回退，这里拦的是回退没
    # 做成、或现场被别的手动过的情形——故判 environment 而非 contract：它不是
    # 提案的毛病，重提同样参数救不了。树定位不出时放行，与 import 交叉验证同
    # 一条降级纪律（探不出不拦，让失败自己报）
    from msagent.tuner_orchestrator.executors import patch as pt

    for tree in pt.editable_trees(deps):
        status = pt.tree_status(deps, tree)
        if status.is_git and status.modified:
            preview = "、".join(status.modified[:3])
            suffix = " 等" if len(status.modified) > 3 else ""
            return failed(
                f"基线要求未改动的实现，而工作树 {tree} 上还有 "
                f"{len(status.modified)} 个已跟踪改动（{preview}{suffix}）。"
                "先回退再重提——量脏树的基线会把每个优化都判成无收益。"
                "口径拨回时控制面会按 patch 记录自动回退；走到这一步说明回退"
                "没做成或现场另有来历，须先查清再继续",
                ERROR_ENVIRONMENT,
                metrics={
                    # 净树门拒收章（#57，11-08 115 run B 实锤）：environment 类前置
                    # 门拒绝此前不进任何窗（bench 窗只数 build 类）——三连拒直落
                    # 熔断，--unblock 只清计数、门条件是树面事实必然再熔断，agent
                    # 环结构性不可达。章随失败行落 metrics，停派窗（
                    # om.gate_failure_state）按键比对「现场一字未变」开窗、树净
                    # 即窗关自动重派——回退这件事终于有人能做了
                    "dirty_tree": str(tree),
                    "dirty_modified": sorted(status.modified),
                },
            )

    # **先测量，后落 scope。** scope 记的是"这次测量用的口径"，而失败的测量没有口径
    # 可记。原先的顺序（先写再测）在每次失败后都留下一份字段半空的 scope——而
    # ``op.perf`` 正是从 scope 读回口径，于是一次失败的基线会给复测喂一份残缺口径。
    # 真机上确实留下了一份 ``benchmark_command`` 为 null 的 scope.json，它还让
    # "为什么会这样"查起来多绕了一圈：那份残留看着像"已经提过案了"。
    # （"后落"的完整边界在下面写盘处：读数落盘成功才写，测量成功不够。）
    kernel_avg_us, note = _measure(deps, params, log_path=base / "baseline_bench.log")
    if kernel_avg_us is None:
        # 工作目录类失败的指路在 note 原文里（_work_dir 的 ValueError），直出
        # 不再拼读法尾巴——「核对基准命令输出与读法」对它是错向：读法还没轮到读。
        # 字面出路尾巴（验收条款：拒绝文案带「下一步怎么做」段）保留——与读法
        # 尾巴两类语义不同，指引在渲染面才算数
        if note.startswith("工作目录不存在"):
            return failed(
                note + "——改提现场已存在的目录后重提", ERROR_CONTRACT
            )
        # 两种"没测到"处置不同：基准命令本身跑不动（非零退出）是候选起不来的
        # 证据——当前候选连续两次即换次候选（REJECT_ENV_OR_BUILD，协调器按
        # ERROR_BUILD 失败行数出）；命令跑完但读不出数是提案的读法问题，重提可救
        if note.startswith(BENCH_EXIT_FAILED):
            return failed(
                f"基准命令跑不动：{note}——当前候选连续两次即按换次候选处理",
                ERROR_BUILD,
            )
        return failed(
            f"基线测量未得到耗时：{note}"
            "——核对基准命令输出与读法（timing_regex/timing_json_field）后重跑",
            ERROR_CONTRACT,
        )

    try:
        result = _record_result(
            deps,
            params,
            variant="baseline",
            output_dir=base / "baseline",
            kernel_avg_us=kernel_avg_us,
            # 基线是未改动的实现，按定义即当前正确行为——它就是后续精度比对的参照
            precision="pass",
            log_path=base / "baseline.log",
        )
    except ValueError as exc:
        return failed(str(exc) + "——按报错修正后重提", ERROR_CONTRACT)
    if not result.ok:
        return failed(f"基线落盘失败：{result.error_summary()}", ERROR_SCRIPT)

    # **读数落盘成功才写 scope——scope 与基线读数必须出自同一次成功的任务。**
    # 此前 scope 先落（测量成功即写），result_saver 失败就停在中间：盘上是
    # "新口径 scope + 旧口径基线读数 + 旧登记 sha"的拼盘——完整性校验按篡改拦下，
    # 而口径比对 plan 又一致，stale 拨不回去，重派门也打不开，机器卡死在两道门
    # 之间（真机 op.baseline-0056 即如此，timing_method 自由文本传进枚举参数报
    # invalid choice）。失败的任务不留口径记录，旧 scope 对新提案自然 stale，
    # 机器自己拨回重测。
    (base / "scope.json").write_text(
        json.dumps(scope, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    rel = (base / "scope.json").relative_to(deps.run_dir).as_posix()
    return succeeded(
        artifacts=[artifact(rel, "op_scope")],
        metrics={
            "op": params["op"],
            "shapes": len(shapes),
            "kernel_avg_us": kernel_avg_us,
            "timing_source": note,
        },
        evidence=[{"path": rel, "fields": ["shapes_topn", "timing"]}],
    )


def msopprof_argv(args: Any, mode: str = "device") -> tuple[list[str], str]:
    """入：提案给的采集参数、运行模式。出：``(argv, 错误说明)``，说明为空即可用。

    **两种形态，判定只有这一份**（``op.plan`` 落盘前与 ``op.msopprof`` 执行前共用，
    分开写会漂成"提案收下了执行器跑不了"）：

    * 列表——现成 argv，逐项接在 ``msprof op`` 后（simulator 模式插 ``simulator``
      子命令）；
    * 字典——只认 ``command`` 键：一条完整的 shell 命令行，经 ``bash -c`` 执行。
      真机两轮提案的自然产出都是这个形态：十来个说明键 + 一条整串命令，而唯一
      可执行的内容是那条命令（含 env 前缀与 ``&&``，必须过 shell 解释，直接
      execve 会把整串当程序名）。逼提案翻译成列表只是多一轮往返，翻译本身
      不增加任何信息——故收下 command 原样执行，其余键不参与执行，mode 也
      不注入（命令是自含的）。
    """
    if isinstance(args, dict):
        command = args.get("command")
        if isinstance(command, str) and command.strip():
            return ["bash", "-c", command], ""
        return [], (
            "msopprof_args 给了字典但缺可执行的 command——字典形态只认 command 键"
            "（一条完整的 shell 命令行，含 env 前缀与 &&，控制面经 bash -c 执行），"
            "其余键仅作说明。没有 command 就没有可执行的内容"
        )
    if isinstance(args, list) and all(
        isinstance(item, (str, int, float)) and not isinstance(item, bool)
        for item in args
    ):
        argv = ["msprof", "op"]
        if mode == "simulator":
            argv.append("simulator")
        return argv + [str(item) for item in args], ""
    return [], (
        "msopprof_args 须是 `msprof op` 的参数列表（探测 --help 后照抄 `--flag "
        "value` 列表项，执行时原样接在 `msprof op` 后），或含 command 键的字典"
        "（command 给一条完整的 shell 命令行，控制面经 bash -c 执行）——"
        "其余形态执行不了"
    )


def pin_msopprof_output(argv: list[str], output_dir: Path) -> list[str]:
    """把采集命令里的 ``--output`` 钉到本次验收目录，返回重写后的 argv。

    病灶（1.95 真机 0037/0045/0052 三连败熔断）：验收目录按次隔离是执行器跑时
    ``strftime`` 生成的 ``msopprof/<时间戳>/``（⑥c），提案面不可能预知秒级
    时间戳，msprof 又会在 ``--output`` 下自建 ``OPPROF_*`` 子层——提案无论把
    ``--output`` 写成什么，要么指不进本次验收目录、要么差一层。验收
    ``rglob("*.csv")`` 递归能容下 OPPROF 子层，容不下「落到了验收目录之外」。
    采集参数的其余选择权仍在提案（指标、shape、replay 模式），只有**落点**
    这一项由执行器单方面定——它与验收目录是同一事实的两面，本就该同源：
    提案申报的 ``--output`` 语义退化为「申报它知道数据该归哪一族」（落盘门
    仍按此校验提案面自洽），实际落点以执行器为准。

    入：``argv`` msopprof_argv 产出（bash -c 串形态或 msprof 直跑列表形态）、
    ``output_dir`` 本次验收目录。出：重写后的新列表，原 argv 不动。
    """
    if not argv:
        return list(argv)
    target = str(output_dir)
    out = list(argv)
    # 列表项形态：--output=VAL 或 --output VAL 两式
    for index, item in enumerate(out):
        if item.startswith("--output="):
            out[index] = f"--output={target}"
        elif item == "--output" and index + 1 < len(out):
            out[index + 1] = target
    # bash -c 串形态：值可能带引号或裸写，与 msopprof_output_target 的提取
    # 正则同一覆盖面（= 分隔/空格分隔/单双引号），否则「门里认的形态执行器
    # 改不动」——又一处口径漂
    pattern = r"--output(?:=|\s+)(?:\"([^\"]*)\"|'([^']*)'|([^\s&;\"']+))"
    replacement = f"--output={target}"

    def _sub(match: "re.Match[str]") -> str:
        return replacement

    for index, item in enumerate(out):
        if isinstance(item, str) and "--output" in item:
            out[index] = re.sub(pattern, _sub, item)
    return out



def msopprof_output_target(args: Any) -> Path | None:
    """入：提案给的采集参数（列表或含 ``command`` 的字典）。出：``--output`` 的值。

    **只提取不判对错**——对错由两处调用方各定：``op.plan`` 落盘前要求它等于
    验收目录（绝对路径），本执行器在验收落空时拿它做诊断（"采集其实落到了
    哪"）。两处共用一份提取，口径不会漂成"plan 认的路径执行器读不出来"。

    **字典形态优先读结构化键，regex 扫 command 只作兜底。** 真机 27B round-2
    r002-op.plan-0005（backup 通道、torch_npu profiler 经服务 HTTP 端点采集、
    非 msprof CLI）：顶层 ``--output``/``output`` 键本身干净，而 ``command``
    里一句纯装饰性的日志 marker（``MARKER='--output=<path>'; echo ...``，
    不参与任何真实采集/搬运逻辑）恰好含 ``--output=`` 子串——regex 的裸词
    分支不排除引号字符，贪婪吃到了那句赋值闭合的单引号，判出一个带尾缀
    引号、永远对不上验收目录的路径，把本该通过的提案拒了。结构化键没有
    引号/转义歧义，agent 显式给出时就该直接采信，不必劳烦正则去自由文本里
    猜；没给结构化键的旧形态（真机两轮提案的自然产出，整串命令行里内嵌
    ``--output``）才落回 regex 兜底。
    """
    if isinstance(args, dict):
        structured = args.get("--output") or args.get("output")
        if isinstance(structured, str) and structured.strip():
            return Path(structured.strip())
        match = re.search(
            r"--output(?:=|\s+)(?:\"([^\"]+)\"|'([^']+)'|([^\s&;]+))",
            str(args.get("command") or ""),
        )
        if match is None:
            return None
        return Path(match.group(1) or match.group(2) or match.group(3))
    if isinstance(args, list):
        items = [str(item) for item in args]
        for index, item in enumerate(items):
            if item == "--output" and index + 1 < len(items):
                return Path(items[index + 1])
            if item.startswith("--output="):
                return Path(item.split("=", 1)[1])
    return None


def msopprof(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """采集算子级性能数据（``msprof op`` 上板，或 simulator）。

    入：``context.task.params`` 需含 ``op``；支持 ``args``（采集参数，来自
    ``op.plan`` 的提案）、``mode``（``device`` / ``simulator``，缺省 device）、
    ``round_no``。出：成功时产物为 ``tuning/<op>/msopprof/<采集时刻>/
    manifest.json``（本次交付 CSV 的清单；CSV 本体同目录）。

    **产物按次隔离（⑥c，10-29 用户：改对目录结构即天然隔离——快照差集刀
    撤销，那是在错误结构上补记账）**：每次采集各落 ``msopprof/<时间戳>/``
    子目录，交付清点与 manifest 只认本子目录——同轮重采不再累计清点，
    空交付件（exit 0 零 CSV）不会被本目录早前的 CSV 掩蔽成 succeeded
    （#53「掩蔽 succeeded 幂等粘死」形态的结构性消除）。旧 run 的平铺
    CSV 兼容读（读侧一律 rglob 递归，共享 msopprof/ 只留读旧轮次）；
    判定侧的陈旧键控仍按 plan 纪元（``_fresh_nonempty``）。

    **采集参数可由 agent 提案，执行权在代码。** 这是度量主权在采集这一环的落点：
    提案能决定用哪组 shape、采哪些指标，决定不了"自己跑一次采集"——那样采出来的
    数据与基线不同口径，而不同口径的两个数相减得到的不是收益。

    **不跨 CANN/SoC 复制参数**：真实参数集随版本变化，故由提案给出（agent 会先探测
    本机 ``msprof op --help``），此处只负责执行与落盘。
    """
    params: dict[str, Any] = context.task.params
    base = _tuning_dir(deps, params)
    if base is None:
        return failed(
            "缺少算子名，无法定位调优产物目录——提案里带上 op 后重提",
            ERROR_CONTRACT,
        )

    extra = params.get("args")
    if not extra:
        return failed(
            "缺少采集参数——msprof op 的参数集随 CANN/SoC 变化，不得跨版本复制，"
            "须由提案给出（agent 先探测本机 `msprof op --help`）",
            ERROR_CONTRACT,
        )
    # **形态判定与提案侧共用**（msopprof_argv）：列表是现成 argv；字典只认
    # command——真机两轮提案的自然产出都是"说明键 + 一条整串命令行"，唯一可执行
    # 的内容是那条命令（含 env 前缀与 &&，必须过 shell）。此前只认列表，真机上
    # agent 连提两轮字典形态，拒收换来的只是多一轮往返而不是更好的参数
    # plan 没写 mode 时派发侧落下的是显式 None（键在值空），get 的缺省不触发——
    # 真机 metrics 里落过 mode="None"。``or`` 兜底：None 与缺键都落 device
    mode = str(params.get("mode") or "device")
    argv, form_error = msopprof_argv(extra, mode)
    if form_error:
        return failed(
            form_error + "——按报错修正采集参数形态后重提", ERROR_CONTRACT
        )
    if isinstance(extra, dict):
        # 字典形态的 command 也是一条 shell 命令行，env 前缀同样会盖掉 run 的
        # 分配卡——与基准、精度两处同一道门（真机 plan 带的精度命令就钉过分配外
        # 的卡 2，那里有别人的常驻服务）
        pin = _foreign_card_pin(str(extra.get("command") or ""), params)
        if pin:
            return failed(
                f"采集命令把可见卡钉在 {pin}，而本 run 分到的是 "
                f"{params.get('npu_devices')}——提案不得复述卡号，卡由控制面按 run "
                "配置注入。跑在分配外的卡上挤的是别人的任务；去掉 "
                "ASCEND_RT_VISIBLE_DEVICES 前缀重提",
                ERROR_CONTRACT,
            )

    # 每次采集一个子目录（⑥c）：交付清点只认本次，重采不累计、空交付不被
    # 旧 CSV 掩蔽。时间戳名——无需状态、天然按次唯一，排序即新旧
    output_dir = base / "msopprof" / time.strftime("%Y%m%d-%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=True)
    log_rel = output_dir.relative_to(deps.run_dir).as_posix()
    # 落点与验收同源（1.95 三连败病灶）：--output 在执行瞬间钉到本次验收目录
    # ——时间戳提案面不可预知，申报值只留作提案面自洽校验，不再承载
    # 「数据实际落哪」。msprof 在 --output 下自建的 OPPROF_* 子层由验收
    # rglob 递归覆盖
    argv = pin_msopprof_output(argv, output_dir)
    started = time.time()

    try:
        # 相对 work_dir 按 run 目录归一（``_work_dir`` 的教训记录）
        params = {**params, "cwd": _work_dir(deps, params)}
    except ValueError as exc:
        return failed(str(exc) + "——按报错修正后重提", ERROR_CONTRACT)
    returncode, out, err = deps.scripts._executor(  # noqa: SLF001 - 非 skill 脚本
        argv,
        cwd=params.get("cwd"),
        env=_device_env(params),
        timeout=int(params.get("timeout_sec", 3600)),
    )
    # 日志跟本次交付同目录（此前落 base/msopprof.log，同轮重采互相覆盖——
    # 排障翻的是哪一次的命令行无从知道）
    (output_dir / "msopprof.log").write_text(
        f"$ {' '.join(argv)}\n[exit {returncode}]\n{out}\n--- stderr ---\n{err}\n",
        encoding="utf-8",
    )
    if returncode != 0:
        return failed(
            f"msOpProf 采集失败（exit {returncode}）：{(err or out or '')[-500:]}",
            ERROR_SCRIPT,
        )

    # **退出码 0 不等于采到了：msprof 对坏参数也退 0（真机验出）。** 空交付件在
    # 这里就判失败，不记成功——记了成功会被幂等复用，重收集原样复用空结果，
    # OT-3 只能一遍遍拒绝同一份空。交付件的**质量**（列全不全、指标够不够）仍归
    # OT-3 判：那类失败每次重收集都有意义，而"一个 CSV 都没有"重试也不会变好
    produced = sorted(output_dir.rglob("*.csv"))
    if not produced:
        # 落空诊断先看参数里的 --output 指到哪：真机 27B 的形态是 msprof 采集
        # 成功、四件 CSV 落在 plan 自选的目录，验收目录空——三次同败熔断后才由
        # 部署侧翻 msopprof.log 查到路径约定不一致。把"落到了哪"直接写进拒文，
        # 第三次的 255s 不用再烧（plan 落盘门已在源头拦新提案，此处兜存量盘）
        detail = (
            "msprof 退出码 0 但采集目录没有任何 CSV——退出码不可信（真机验出"
            "对坏参数也退 0），空交付件按采集失败处理。"
        )
        stray_target = msopprof_output_target(extra)
        if stray_target is not None:
            # 只认本次执行开始后新落的 CSV：stray 目录常是 msopprof/ 根，
            # 旧轮次的历史 CSV 都躺在那里——不过滤时"落到了哪"的诊断会把
            # 上一轮的交付件算成这一轮的，指着历史账教 agent 修一个已经
            # 不存在的问题（1.95 0052 的拒文就是这么把修复方向带偏的）
            stray = (
                sorted(
                    path
                    for path in stray_target.rglob("*.csv")
                    if path.stat().st_mtime >= started
                )
                if stray_target.is_dir()
                else []
            )
            if stray:
                detail += (
                    f"采集其实落到了 {stray_target}（本次新落 {len(stray)} 份 "
                    f"CSV）——--output 与验收约定不一致，验收只认 {output_dir}。"
                    "落点改写应在执行瞬间把 --output 钉到验收目录，没钉上＝改写"
                    "面漏了这条命令形态；翻 msopprof.log 的命令行核对实际"
                    "--output 值"
                )
            else:
                detail += (
                    f"核对本次采集日志 {log_rel}/msopprof.log 里的命令行"
                    "与 msprof 的报错"
                )
        else:
            detail += (
                "参数里没给 --output——msprof 会把交付件落在运行目录（工程仓）"
                f"里，验收目录必空。经 op.plan 重提，--output 给绝对路径 "
                f"{output_dir}"
            )
        # 空交付件的落空原因常就打在 msprof 自己的输出里（真机 #52：plan 命令
        # 裸指物理卡号，子进程可见域只有 run 分配，EE1003 落在 stderr 而 msprof
        # 吞子进程崩溃照退 0）。err/out 全程在手，exit≠0 分支本就渲染 [-500:] 尾
        # 行——空交付件分支却只教「核对 msopprof.log」，把诊断寄望在 agent 会主
        # 动翻文件上：证据不在渲染面＝不存在（#51 同病，profiler 通道复发）
        tail = (err or out or "").strip()
        if tail:
            detail += (
                f"msprof 自身输出末尾（完整见 {log_rel}/msopprof.log）："
                f"{tail[-500:]}"
            )
        return failed(detail, ERROR_SCRIPT)
    # **产物登记只认文件**（store.register 对目录抛 FileNotFoundError）。此前
    # 声明的是目录本身，真机上 400 份 CSV 明明采到了、任务却按 missing_artifact
    # 记败——与"零 CSV 判失败"两头堵。落一份清单文件并声明它：清单即交付件的
    # 摘要，可 hash 可对账；清单与成功判据出自同一份 glob，两处口径不会漂
    manifest = output_dir / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "csv_files": [
                    {
                        "name": p.relative_to(output_dir).as_posix(),
                        "bytes": p.stat().st_size,
                    }
                    for p in produced
                ],
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    rel = manifest.relative_to(deps.run_dir).as_posix()
    return succeeded(
        artifacts=[artifact(rel, "op_msopprof")],
        metrics={"mode": mode, "csv_files": len(produced)},
    )


def bound_analyze(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """对 msOpProf 交付件做 Bound 初筛。

    入：``context.task.params`` 需含 ``op``；支持 ``msprof_dir``（缺省取
    ``tuning/<op>/msopprof``）、``round_no``。
    出：成功时产物为 ``tuning/<op>/bound_report.json``。

    **初筛给的是候选方向，不是结论。** 证据链与置信度由提案（``op.bound_verdict``）
    补齐后写入 ``bound.json``，OT-4 判的是后者——无证据不得先猜瓶颈。
    """
    params: dict[str, Any] = context.task.params
    base = _tuning_dir(deps, params)
    if base is None:
        return failed(
            "缺少算子名，无法定位调优产物目录——提案里带上 op 后重提",
            ERROR_CONTRACT,
        )

    msprof_dir = Path(str(params.get("msprof_dir") or base / "msopprof"))
    if not msprof_dir.is_dir():
        return failed(
            f"msOpProf 采集目录不存在：{msprof_dir}——Bound 初筛需要指标 CSV"
            "——先跑 op.msopprof 生成指标 CSV 后重提；该算子 msopprof CLI 覆盖"
            "不了（如通信算子无 PipeUtilization CSV）时走 backup 弹性判读路："
            "自己采集（如 torch_npu profiler）或引用 skill 的 diagnose-* 文档"
            '判读，用 bound_verdict 带 channel="backup" 与 basis 落盘',
            ERROR_CONTRACT,
        )

    output = base / "bound_report.json"
    result = deps.scripts.run(
        OPS_SKILL,
        "bound_analyzer.py",
        ["--msprof-dir", str(msprof_dir), "--output", str(output)],
        output_path=output,
        timeout_sec=params.get("timeout_sec", 600),
        log_path=base / "bound.log",
    )
    report = result.output
    if not isinstance(report, dict):
        return failed(f"Bound 初筛未产出结果：{result.error_summary()}", ERROR_SCRIPT)

    rel = output.relative_to(deps.run_dir).as_posix()
    return succeeded(
        artifacts=[artifact(rel, "bound_report")],
        metrics={"bound": report.get("bound"), "occupancy": report.get("occupancy")},
        evidence=[{"path": rel, "fields": ["bound"]}],
    )


def caller_scan_filename(term: str) -> str:
    """入：``term`` 搜索词。出：该词的调用方清单产物文件名。

    按词哈希隔离：换词即换文件，多份清单并存互不覆写——产物层按 sha 登记内容，
    同一路径改写就是「已登记产物不可改写」要拦的形态，触发通道的复用兜底也靠
    这个规则重建路径（``tasks/caller_tools.py``，``run_test`` 同款兜底）。
    """
    digest = hashlib.sha1(term.encode("utf-8")).hexdigest()[:8]
    return f"caller_scan_{digest}.json"


def _scan_callers(
    tree: Path, term: str
) -> tuple[list[dict[str, Any]], int, bool]:
    """入：``tree`` 工程树根、``term`` 搜索词。出：``(命中清单, 扫过文件数, 是否截断)``。

    标识符边界匹配（``Greater`` 不命中 ``GreaterOrEqual``）；跳过黑名单目录、
    过大文件与解码失败的内容；遍历与命中均排序——同一棵树产出同一份产物
    （幂等复用按内容哈希登记，乱序会让"复用"长出一份新文件）。
    """
    pattern = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(term)}(?![A-Za-z0-9_])")
    matches: list[dict[str, Any]] = []
    files_scanned = 0
    visited = 0
    truncated = False
    for dirpath, dirnames, filenames in os.walk(tree):
        dirnames[:] = sorted(d for d in dirnames if d not in _CALLER_SCAN_SKIP_DIRS)
        for name in sorted(filenames):
            if (
                visited >= _CALLER_SCAN_MAX_FILES
                or len(matches) >= _CALLER_SCAN_MAX_MATCHES
            ):
                truncated = True
                return matches, files_scanned, truncated
            visited += 1
            path = Path(dirpath) / name
            try:
                if path.stat().st_size > _CALLER_SCAN_MAX_FILE_BYTES:
                    continue
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                # 二进制或读不动的文件没有调用方可言，跳过不算失败
                continue
            files_scanned += 1
            for lineno, line in enumerate(text.splitlines(), start=1):
                if pattern.search(line):
                    matches.append(
                        {
                            "file": path.relative_to(tree).as_posix(),
                            "line": lineno,
                            "text": line.strip()[:_CALLER_SCAN_MAX_LINE_CHARS],
                        }
                    )
    truncated = len(matches) >= _CALLER_SCAN_MAX_MATCHES
    return matches, files_scanned, truncated


def caller_scan(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """反查算子调用方（⑥d：机制②的会话内通道——agent 调、机器执行、产出落盘）。

    入：``context.task.params`` 需含 ``op``；支持 ``term``（搜索词，缺省为算子名）、
    ``round_no``。grep 目标是 ``tuning/<op>/plan.json`` 落盘的 ``work_dir`` 那棵
    工程树——调用方就在调用发生的地方；相对路径先锚 run 目录再核（与 msopprof
    执行器的 ``_work_dir`` 同一条归一纪律，115 serial 8 的教训）。
    出：成功时产物为 ``tuning/<op>/caller_scan_<词哈希>.json``——逐条给文件、
    行号与命中行。清单不回传给 agent，经 ``get_artifact`` 读（与 bound 初筛同一条
    防自证纪律）。
    """
    params: dict[str, Any] = context.task.params
    base = _tuning_dir(deps, params)
    if base is None:
        return failed(
            "缺少算子名，无法定位调优产物目录——提案里带上 op 后重提",
            ERROR_CONTRACT,
        )
    op = str(params.get("op") or "")
    raw_term = str(params.get("term") or "").strip()
    term = raw_term or op
    if len(term) > 200:
        return failed(
            f"搜索词过长（{len(term)} > 200 字符）——反查的是符号名，不是一段文本"
            "——把 term 换成符号名后重提",
            ERROR_CONTRACT,
        )

    plan: dict[str, Any] = {}
    try:
        loaded = json.loads((base / "plan.json").read_text(encoding="utf-8"))
        plan = loaded if isinstance(loaded, dict) else {}
    except (OSError, json.JSONDecodeError):
        plan = {}
    work_dir = str(plan.get("work_dir") or "").strip()
    if not work_dir:
        return failed(
            "plan.json 没落 work_dir——调用方反查没有树可查。经 emit_intent 重提 "
            "op.plan 带 work_dir（工程命令的工作目录，树相对/绝对均可）即接通",
            ERROR_CONTRACT,
        )
    from msagent.tuner_orchestrator.executors import patch as pt

    anchored = pt._anchor_work_dir(deps, work_dir)  # noqa: SLF001 - 归一纪律单点
    if anchored is None or not anchored.is_dir():
        return failed(
            f"work_dir 解不开或不是目录：{work_dir}——核对 plan.json 里记的工程树"
            "是否还在（相对路径须在 run 目录内）",
            ERROR_ENVIRONMENT,
        )

    matches, files_scanned, truncated = _scan_callers(anchored, term)
    payload = {
        "op": op,
        "term": term,
        "work_dir": str(anchored),
        "files_scanned": files_scanned,
        "match_count": len(matches),
        "truncated": truncated,
        "matches": matches,
    }
    path = base / caller_scan_filename(term)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    rel = path.relative_to(deps.run_dir).as_posix()
    return succeeded(
        artifacts=[artifact(rel, "caller_scan")],
        metrics={
            "term": term,
            "matches": len(matches),
            "files_scanned": files_scanned,
            "truncated": truncated,
        },
    )


def accuracy(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """跑本轮 patch 的精度全集。

    入：``context.task.params`` 需含 ``op``、``edit_round``、``command``（工程自带
    的精度测试命令）；支持 ``accuracy_regex``（精度读法，来自 op.plan——输出中
    命中它才算测到了读数）、``cwd``、``round_no``。
    出：成功时产物为 ``tuning/<op>/rounds/<i>/accuracy.json``，带 ``verdict_basis``
    记判据口径（``exit_code`` 或 ``exit_code+accuracy_regex``）。

    **精度不通过不判任务失败**——那是有效的业务结论，须落盘供子状态机路由（回滚本轮
    diff 换机制）。任务失败只指"测试没跑成"：给了 ``accuracy_regex`` 而退出码 0
    却无读数（真机 27B：服务未起时 aisbench 外壳照样退出码 0——假 pass 落过
    events 档案）在此拦下，不落精度结论。

    **非 .py 触面先过预量重建环（刀8，rebuild.ensure_rebuilt）**：C++/kernel
    编辑须编译成算子包、隔离安装、测量子进程加载新二进制，读数才算新栈的（27B
    病灶：改动在 ops-nn，读数盖的却是装机那份预编译件）。编译失败＝任务失败
    （build_failed 族，拒文带日志尾与出路），测量预算不烧；纯 .py 编辑照旧不
    编译（新进程即生效）。

    **重建成功后另过参考对齐门（刀8 Step 2，rebuild.ensure_aligned）**：按
    scope 冻结的 shapes_topn 跑 reference（torch/torch_npu 原生等价实现）与
    candidate（编译进栈后的 kernel）两腿，Cosine > 0.999 或 MAE < dtype 容差
    判过。对齐未过＝accuracy_mismatch 族任务失败（不烧测量预算），拒文带最差
    shape 读数与修编辑的出路；纯 .py / 无编辑轮与重建同构跳过。
    """
    params: dict[str, Any] = context.task.params
    base = _tuning_dir(deps, params)
    if base is None:
        return failed(
            "缺少算子名，无法定位调优产物目录——提案里带上 op 后重提",
            ERROR_CONTRACT,
        )
    command = params.get("command")
    if not command:
        return failed(
            "缺少精度测试命令——容差只能来自工程现有测试，不得由控制面臆造"
            "——提案里带上 command（工程现有测试的命令行）后重提",
            ERROR_CONTRACT,
        )

    round_dir = base / "rounds" / str(params.get("edit_round", 1))
    round_dir.mkdir(parents=True, exist_ok=True)
    # 抄当前编辑的事实（真机 #1）：同轮内再次落盘编辑后，这份精度结论属于哪次
    # 编辑就说不清了——组装与门禁按指纹对账，对不上的结论不顶门。事实与预量
    # 重建环（刀8）同源取值：rebuild.edit_facts 与此处盖章原是同一双源回落
    # （轮产物优先、patch 缺席从工作树现抄），合到一处取值，盖章与"要不要重
    # 编译"不会各说各话。**不把 params 的 cwd 当编辑树传下去**：cwd 的上游是
    # plan.json 的 work_dir＝**量具的工作目录**（bench 在工程仓下跑），与编辑
    # 落点在 27B 形态下结构上是两样东西（编辑在 <run>/cann-src 的克隆仓）——
    # 拿它当声称的编辑树，核验必败且失败文案会说一句假话。编辑树由
    # patch.discover_edit_trees 按位置发现（判据同口径、歧义不猜）
    from msagent.tuner_orchestrator.executors import rebuild as rb

    facts = rb.edit_facts(deps, round_dir)
    measured_diff_sha256 = facts.fingerprint
    if isinstance(command, str):
        # 提案的天然形态是一条 shell 命令行（含 env 前缀与 &&，须过 shell 解释）。
        # 此前把整串当 argv[0]——真机 op.accuracy 三连败熔断：
        # FileNotFoundError: 'ASCEND_RT_VISIBLE_DEVICES=2 /usr/local/…/python3 …'。
        # _measure 同文件早写过这条教训（字符串命令过 bash -c），这里没跟上，
        # "同一教训修一半"的第四次。列表形态是现成 argv，原样执行
        pin = _foreign_card_pin(command, params)
        if pin:
            return failed(
                f"精度命令把可见卡钉在 {pin}，而本 run 分到的是 "
                f"{params.get('npu_devices')}——提案不得复述卡号，卡由控制面按 run "
                "配置注入。跑在分配外的卡上挤的是别人的任务；去掉 "
                "ASCEND_RT_VISIBLE_DEVICES 前缀重提",
                ERROR_CONTRACT,
            )
        argv = ["bash", "-c", command]
    else:
        argv = [str(item) for item in command]
    try:
        # 相对 work_dir 按 run 目录归一（``_work_dir`` 的教训记录）
        params = {**params, "cwd": _work_dir(deps, params)}
    except ValueError as exc:
        return failed(str(exc) + "——按报错修正后重提", ERROR_CONTRACT)
    # 预量重建环（刀8）：非 .py 触面（C++/kernel）先把当前编辑树编译进栈，读数
    # 才算新栈的——27B 病灶即在此（agent 改 ops-nn 的 op_host 路由谓词，测量盖
    # 的却是装机那份预编译件）。放在一切便宜拒收之后、测量子进程之前：纯 .py
    # 触面按构造跳过（新进程即生效），同指纹且产物在也跳过（stamp 幂等）
    scope = _read_json(base / "scope.json")
    rebuild = rb.ensure_rebuilt(
        deps,
        round_dir,
        facts=facts,
        op=str(params.get("op") or ""),
        soc=str(params.get("soc") or ""),
        compile_target=str((scope or {}).get("compile_target") or ""),
    )
    if not rebuild.ok:
        return failed(rebuild.error, rebuild.error_class, metrics=rebuild.metrics)
    # 生效门（11-04 批）：重建成功后、对齐门前——编译成功不等于生效，探针（cand
    # 对齐腿带 LD_DEBUG=files）核测量进程加载账命中 scope 冻结的生效件；判负按
    # env_or_build 处置（直出 REJECT_ENV_OR_BUILD）。一腿两判：腿产物留盘，对齐
    # 门按指纹＋腿契约复用，零额外测量
    effective = rb.ensure_effective(
        deps,
        round_dir,
        facts=facts,
        op=str(params.get("op") or ""),
        scope=scope,
        cand_env=_device_env(params, rebuild.env),
        cwd=params.get("cwd"),
    )
    if not effective.ok:
        return failed(effective.error, effective.error_class, metrics=effective.metrics)
    # 参考对齐门（刀8 Step 2）：重建成功后、测量子进程前——kernel/C++ 轮的读数
    # 先过「候选栈 vs 语义参考实现」的数值门。reference 腿不注入（语义参考不
    # 依赖被测栈）、candidate 腿注入重建环境（对齐的就是刚编译进栈的那份）；
    # 跳过判定与重建同构（纯 .py / no_edit），同指纹有结论不重跑两腿（幂等）
    align = rb.ensure_aligned(
        deps,
        round_dir,
        facts=facts,
        op=str(params.get("op") or ""),
        scope=scope,
        ref_env=_device_env(params),
        cand_env=_device_env(params, rebuild.env),
        cwd=params.get("cwd"),
    )
    if not align.ok:
        return failed(align.error, align.error_class, metrics=align.metrics)
    returncode, out, err = deps.scripts._executor(  # noqa: SLF001 - 工程自带命令
        argv,
        cwd=params.get("cwd"),
        env=_device_env(params, rebuild.env),
        timeout=int(params.get("timeout_sec", 3600)),
    )

    # 「测试没跑成」的证据留存（真机 27B run A：op.accuracy 三死全在 exit 0，
    # 失败行只有一句死文案——判据错没错、输出长什么样，什么都没留下，agent
    # 诊断不出、事后取证靠猜）。输出尾（两流各 4000，与成功侧 accuracy.json
    # 同界）、判据原文一并落 rounds/<i>/accuracy.invalid.json（与成功侧同目录
    # 可对照）；metrics 进失败行（dispatcher 持久化非空 metrics），路径进拒文
    # ——下面三个「不落精度结论」分支共用
    def _invalid_evidence(reason: str) -> tuple[dict[str, Any], str]:
        payload = {
            "reason": reason,
            "exit_code": returncode,
            "measured_diff_sha256": measured_diff_sha256,
            "command": [str(item) for item in argv],
            "accuracy_regex": params.get("accuracy_regex"),
            "stdout_tail": (out or "")[-4000:],
            "stderr_tail": (err or "")[-4000:],
        }
        path = round_dir / "accuracy.invalid.json"
        path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        rel = path.relative_to(deps.run_dir).as_posix()
        return (
            {
                "accuracy_invalid_reason": reason,
                "accuracy_regex": payload["accuracy_regex"],
                "stdout_tail": payload["stdout_tail"],
                "stderr_tail": payload["stderr_tail"],
                "evidence_path": rel,
            },
            rel,
        )

    # 失败签名一票否决（真机 27B 第二次假 pass：warmup 全灭时外壳退出码 0、
    # 收尾总结行照打——accuracy_regex 命中了那条两态都打的标记，双判据被击穿；
    # 同一次输出里 AISBenchRuntimeError 与 ERR99999 齐飞）。命中即"测试没跑成"：
    # failed、不落精度结论，优先于退出码与 regex 两个成功判据——它们说的是
    # 外壳的，签名说的是结论的。须在一切成功判据之前判
    fail_hit = next(
        (
            sig
            for sig in ACCURACY_FAIL_SIGNATURES
            if sig in (out or "") or sig in (err or "")
        ),
        None,
    )
    if fail_hit is not None:
        metrics, rel = _invalid_evidence("fail_signature")
        return failed(
            f"精度命令输出含失败签名（{fail_hit}）——测试没有跑成，不得记"
            "精度结论。真机 27B 形态：推理服务未起/运行时异常时 aisbench 外壳"
            "照样退出码 0，退出码与 accuracy_regex 都是外壳的口径。先核对服务"
            f"（curl /v1/models），再重派。两流输出尾与判据原文已留档 {rel}"
            "（失败行 metrics 同带）",
            ERROR_CONTRACT,
            metrics=metrics,
        )

    # 精度读法（真机 27B：serve 未起、:8003 拒连，aisbench 外壳照样退出码 0——
    # "pass": true 假阳性落进 events 档案，agent 认知层自己识破而执行层照记）。
    # 退出码是外壳的，不是结论的；给了 accuracy_regex 的精度命令按"退出码 0
    # 且输出命中读数"双重判据收账——与 perf 的 timing_regex 同一哲学（perf
    # 解析不到耗时即 failed，本处此前唯一退化为退出码判据）。不命中是"测试
    # 没跑成"（failed），不落精度结论——那是测过了才配有的东西。没给
    # accuracy_regex 时维持退出码判据（工程测试集形态——pytest 汇总行自证，
    # 控制面不猜读法），payload 记判据口径，两类结论在档案里可辨
    accuracy_regex = params.get("accuracy_regex")
    if accuracy_regex is not None:
        # 兼搜 stdout 与 stderr（真机 27B 装机后实测：gen_aisbench_cmd.py 的
        # stdout 只有固定三行无成败区分，ais_bench 的读数/Traceback/进度条全走
        # stderr——gen 无 capture 走继承通道，落进这里的 err。判读器静态写死搜
        # 哪条流，与"读法可选"犯的是同一种猜：pytest 汇总行在 stdout、aisbench
        # 完成标记在 stderr，控制面分不出命令形态，regex 在两条流上任一命中即
        # 视为测到读数。只搜一条流的后果比假 pass 更糟——真成功也永远 failed，
        # 直接锁死
        matched = re.search(str(accuracy_regex), out or "") or re.search(
            str(accuracy_regex), err or ""
        )
        verdict_basis = "exit_code+accuracy_regex"
        if returncode == 0 and matched is None:
            metrics, rel = _invalid_evidence("exit0_regex_miss")
            echo = f"accuracy_regex={accuracy_regex!r}"
            # 过转义签名（真机 27B run A 定谳：plan 写成 "accuracy":\\s*"pass"
            # ——反斜杠双写在正则里要求输出中真有字面反斜杠，JSON 精度行永远
            # 没有；而它编译完全合法、op.plan 的编译预检拦不住，三死全在这）
            overescaped = re.search(r"\\\\([sdwbnSDWBN])", str(accuracy_regex))
            hint = (
                f"另：{echo} 反斜杠双写（\\\\{overescaped.group(1)} 形态）——疑似"
                "多包了一层转义：这个形态要求输出里真有字面反斜杠，精度输出"
                "（JSON 行）里不会有——把正则改单层转义后经 op.plan 重提"
                if overescaped is not None
                else ""
            )
            return failed(
                "精度命令退出码 0 但输出中未见精度读数（accuracy_regex 未命中）"
                "——测试没有跑成，不得记精度结论。真机 27B 形态：推理服务未起时"
                "外壳照样退出码 0（假 pass 已落过档案）。先核对服务在不在、精度命令"
                f"打的输出形态是否与 {echo} 相符；确认是判据写错后，改 "
                "accuracy_regex（或精度命令）经 op.plan 重提即起新任务——幂等键"
                "含参数指纹，参数变即新键新任务，本行失败不拦路（同参重派只是"
                f"重烧）。两流输出尾与判据原文已留档 {rel}（失败行 metrics 同带）"
                + hint,
                ERROR_CONTRACT,
                metrics=metrics,
            )
        passed = returncode == 0 and matched is not None
    else:
        verdict_basis = "exit_code"
        passed = returncode == 0
    # 套件自爆退出码（#50，真机 1.95 r27）：apply_penalties 套件首跑第一用例
    # 即自爆 exit 3（ref_chain 广播错），九用例零跑成——而退出码非 0 在此只被
    # 记成 pass=false 的**业务结论**，机器照走 ACCURACY_FAIL_RETRY：烧
    # edit_round、逼换机制，机制却从未被测过（事后取证：编辑无辜，套件修好后
    # 9/9 位精确全过）。退出码语义是套件自己定的（该套件 1=异常、2=断言失败、
    # 3=套件错误；pytest 另一套），控制面不猜——plan 声明哪些码是套件自身
    # 错误，撞码即"测试没跑成"：判任务失败、不落精度结论，与失败签名同位。
    # 判任务失败而非落 false，测量烧的预算由既有失败计数兜住（连败即 blocked）
    suite_codes = params.get("accuracy_suite_error_codes")
    if suite_codes and returncode in suite_codes:
        metrics, rel = _invalid_evidence("suite_self_error")
        return failed(
            f"精度命令退出码 {returncode}，plan 声明它是套件自身错误的码"
            f"（accuracy_suite_error_codes={list(suite_codes)}）——测试没跑成，"
            "不落精度结论：套件自爆是测量无效，不是「未通过」，照 ACCURACY_FAIL_"
            "RETRY 走会烧 edit_round 逼换机制而机制从未被测过。修套件后 resume——"
            f"重派由「未测到」分支自动发生。输出尾已留档 {rel}（失败行 metrics 同带）",
            ERROR_ENVIRONMENT,
            metrics=metrics,
        )
    payload = {
        "pass": passed,
        "exit_code": returncode,
        "verdict_basis": verdict_basis,
        "measured_diff_sha256": measured_diff_sha256,
        "command": [str(item) for item in argv],
        "stdout_tail": (out or "")[-4000:],
        "stderr_tail": (err or "")[-4000:],
    }
    (round_dir / "accuracy.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    rel = (round_dir / "accuracy.json").relative_to(deps.run_dir).as_posix()
    return succeeded(
        artifacts=[artifact(rel, "op_accuracy")],
        metrics={
            "accuracy_pass": payload["pass"],
            "exit_code": returncode,
            "verdict_basis": verdict_basis,
            **rebuild.metrics,
            **effective.metrics,
            **align.metrics,
        },
        evidence=[
            {
                "path": rel,
                "fields": [
                    "pass",
                    "exit_code",
                    "verdict_basis",
                    "measured_diff_sha256",
                ],
            }
        ],
    )


def perf(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """跑本轮 patch 的同口径 microbench 并落结果。

    入：``context.task.params`` 需含 ``op``、``edit_round``；支持与 ``op.baseline``
    同名的计时口径参数。
    出：成功时产物为 ``tuning/<op>/rounds/<i>/`` 下的 result JSON。

    **口径必须与基线一致**（同计时方法、同 warmup/repeat）：口径不同的两个数相减
    得到的不是收益。故参数从 ``scope.json`` 读回而非由调用方另给。

    **非 .py 触面先过预量重建环（刀8，rebuild.ensure_rebuilt）**：与 accuracy
    同款——C++/kernel 编辑先编译进栈再测（隔离安装的算子包路径经 ``env_extra``
    只注入测量子进程；csrc 链产物装在包内、运行时自 prepend，不注入）；纯 .py
    编辑照旧不编译，基线不挂环（基线测的就是装机原栈）。

    **重建成功后另过参考对齐门（刀8 Step 2，rebuild.ensure_aligned）**：与
    accuracy 同款——两腿数值门在测量前把关，未过＝accuracy_mismatch 族任务
    失败（不烧测量预算）；纯 .py / 无编辑轮同构跳过。
    """
    params: dict[str, Any] = context.task.params
    base = _tuning_dir(deps, params)
    if base is None:
        return failed(
            "缺少算子名，无法定位调优产物目录——提案里带上 op 后重提",
            ERROR_CONTRACT,
        )

    scope = _read_json(base / "scope.json")
    if scope is None:
        return failed(
            "缺少 scope.json——计时口径须与基线一致，而口径记在那里"
            "——先跑 op.baseline 生成 scope.json 后重提",
            ERROR_CONTRACT,
        )
    timing = scope.get("timing") or {}
    edit_round = str(params.get("edit_round", 1))
    output_dir = base / "rounds" / edit_round
    # 抄当前编辑的事实（真机 #1）：测量开始前先记"测的是哪份编辑"——同轮内
    # 再次落盘后，这份读数属于哪次编辑就说不清了；组装与门禁按指纹对账，
    # 对不上不顶门。事实与预量重建环（刀8）同源取值（rebuild.edit_facts 与此处
    # 盖章原是同一双源回落），盖章与"要不要重编译"不会各说各话。与精度侧同
    # 口径：cwd 是量具工作目录、不是编辑树，编辑树按位置发现（见精度侧注）
    from msagent.tuner_orchestrator.executors import rebuild as rb

    facts = rb.edit_facts(deps, output_dir)
    measured_diff_sha256 = facts.fingerprint

    # **口径从 scope 读回，包括"用哪条命令测的"。** 计时方法、warmup/repeat 一致还
    # 不够：换一条基准命令测出来的两个数同样不可比，而那种不可比不会报错。故基准
    # 命令与耗时读法也在基线那一步冻结进 scope，此处原样取用，调用方给的不作数。
    measured_params = {
        **params,
        "benchmark_command": scope.get("benchmark_command"),
        "timing_regex": scope.get("timing_regex"),
        "timing_json_field": scope.get("timing_json_field"),
        "cwd": scope.get("cwd") or params.get("cwd"),
    }
    # 预量重建环（刀8）：非 .py 触面（C++/kernel）先把当前编辑树编译进栈，读数
    # 才算新栈的——27B 病灶即在此（agent 改 ops-nn 的 op_host 路由谓词，16-19s
    # 的读数盖的是装机那份预编译件）。放在测量之前、_measure 的便宜拒收拿不到
    # 的信息（触面/编辑树）在此判；纯 .py 触面按构造跳过，同指纹且产物在也跳过
    # （stamp 幂等，EV-1 重派零重复编译）。注入经 env_extra 只进测量子进程
    rebuild = rb.ensure_rebuilt(
        deps,
        output_dir,
        facts=facts,
        op=str(params.get("op") or ""),
        soc=str(scope.get("soc") or params.get("soc") or ""),
        compile_target=str(scope.get("compile_target") or ""),
    )
    if not rebuild.ok:
        return failed(rebuild.error, rebuild.error_class, metrics=rebuild.metrics)
    # 生效门（11-04 批）：与 accuracy 同一任务行顺序（重建→生效→对齐→测量）。
    # 探针环境只进这一条 cand 腿（LD_DEBUG 不进测量子进程与基准腿——量具不失真）
    effective = rb.ensure_effective(
        deps,
        output_dir,
        facts=facts,
        op=str(params.get("op") or ""),
        scope=scope,
        cand_env=_device_env(params, rebuild.env),
        cwd=measured_params.get("cwd"),
    )
    if not effective.ok:
        return failed(effective.error, effective.error_class, metrics=effective.metrics)
    # 参考对齐门（刀8 Step 2）：重建成功后、测量之前——与 accuracy 同一任务行
    # 顺序（重建→对齐→测量）。两腿的环境由 ``_device_env`` 构好传入：reference
    # 不注入、candidate 注入重建环境（cand 腿与测量子进程看同一份栈）
    align = rb.ensure_aligned(
        deps,
        output_dir,
        facts=facts,
        op=str(params.get("op") or ""),
        scope=scope,
        ref_env=_device_env(params),
        cand_env=_device_env(params, rebuild.env),
        cwd=measured_params.get("cwd"),
    )
    if not align.ok:
        return failed(align.error, align.error_class, metrics=align.metrics)
    kernel_avg_us, note = _measure(
        deps,
        measured_params,
        log_path=output_dir / "perf_bench.log",
        env_extra=rebuild.env,
    )
    if kernel_avg_us is None:
        # 工作目录类失败直出（同 baseline：指路在 note 原文里，读法尾巴是错向）
        # 字面出路尾巴保留（验收条款同款，见 baseline 处注释）
        if note.startswith("工作目录不存在"):
            return failed(
                note + "——改提现场已存在的目录后重提", ERROR_CONTRACT
            )
        return failed(
            f"复测未得到耗时：{note}"
            "——核对基准命令输出与读法（timing_regex/timing_json_field）后重跑",
            ERROR_CONTRACT,
        )

    # 本轮精度结论由精度任务落盘；没有它时记 fail 而不是 pass——"没测到"与"测过了
    # 且通过"是两件事，而后者会让一个未验精度的改动进入回灌判定
    accuracy = _read_json(output_dir / "accuracy.json")
    precision = "pass" if (accuracy or {}).get("pass") else "fail"

    try:
        result = _record_result(
            deps,
            {
                **params,
                "soc": scope.get("soc") or params.get("soc"),
                "mode": scope.get("mode") or params.get("mode"),
                "timing_method": timing.get("method"),
                "warmup": timing.get("warmup"),
                "repeat": timing.get("repeat"),
            },
            variant=f"round{edit_round}",
            output_dir=output_dir,
            kernel_avg_us=kernel_avg_us,
            precision=precision,
            log_path=output_dir / "perf.log",
        )
    except ValueError as exc:
        return failed(str(exc) + "——按报错修正后重提", ERROR_CONTRACT)
    if not result.ok:
        return failed(
            f"microbench 结果落盘失败：{result.error_summary()}", ERROR_SCRIPT
        )

    # 子状态机以 perf.json 存在为"已测量"的判据，故另落一份轻量标记：
    # result_saver 的文件名带时间戳，拿它做判据要靠 glob，而判据越直接越好。
    #
    # **收益也在这里算进去。** 此前这份标记只有 measured/variant/timing，而
    # ``freeze_op_inputs`` 读的是 ``speedup_pct``——读一个没人写的字段，于是
    # ``round_speedup_pct`` 恒为 None，OT-7 时代的净收益门永不通过（门已裁撤
    # 10-29，speedup 仍写：审计事实随 predicate_inputs 落档）。与"转录器读 port
    # 而契约写 service_port"同一形状：产出方与消费方各写了一个名字，而缺的那
    # 一格不报错。符号口径由 ``op_machine.timing_delta`` 统一给，不在此处另算
    # 一遍。
    timings = om.round_timings(base, int(edit_round))
    marker = {
        "measured": True,
        "measured_diff_sha256": measured_diff_sha256,
        "variant": f"round{edit_round}",
        "timing": timing,
        **timings,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "perf.json").write_text(
        json.dumps(marker, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    rel = (output_dir / "perf.json").relative_to(deps.run_dir).as_posix()
    return succeeded(
        artifacts=[artifact(rel, "op_perf")],
        metrics={
            "edit_round": edit_round,
            "speedup_pct": timings["speedup_pct"],
            "baseline_us": timings["baseline_us"],
            "after_us": timings["after_us"],
            **rebuild.metrics,
            **effective.metrics,
            **align.metrics,
        },
    )


def delta_report(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """生成前后对比报告 ``comparison.md``。

    入：``context.task.params`` 需含 ``op``、``baseline_result``、``after_result``
    （两份 result JSON 的路径）；支持 ``strict``、``round_no``。
    出：成功时产物为 ``tuning/<op>/comparison.md``——它是结论门禁（OT-6）的输入。
    """
    params: dict[str, Any] = context.task.params
    base = _tuning_dir(deps, params)
    if base is None:
        return failed(
            "缺少算子名，无法定位调优产物目录——提案里带上 op 后重提",
            ERROR_CONTRACT,
        )
    missing = [k for k in ("baseline_result", "after_result") if not params.get(k)]
    if missing:
        return failed(
            f"缺少必需参数：{'、'.join(missing)}"
            "——派发参数里带上所列结果文件的路径后重提",
            ERROR_CONTRACT,
        )

    output = base / "comparison.md"
    # 方向从 scope 读回而非由调用方另给：口径（含方向）的唯一事实源是基线冻下的
    # scope.json，复述一份就有两个事实源，而不一致时不报错
    scope = _read_json(base / "scope.json") or {}
    args = [
        "--baseline",
        str(params["baseline_result"]),
        "--after",
        str(params["after_result"]),
        "--output",
        str(output),
        "--direction",
        str(scope.get("timing_direction") or "lower"),
    ]
    if params.get("strict"):
        args.append("--strict")

    result = deps.scripts.run(
        OPS_SKILL,
        "delta_report.py",
        args,
        timeout_sec=params.get("timeout_sec", 600),
        log_path=base / "delta.log",
    )
    if not result.ok:
        return failed(f"对比报告生成失败：{result.error_summary()}", ERROR_SCRIPT)
    if not (output.is_file() and output.stat().st_size > 0):
        return failed(
            "对比报告生成返回成功，但产物为空"
            "——重跑本任务；再空则对照 delta.log 查明原因后重提",
            ERROR_CONTRACT,
        )

    rel = output.relative_to(deps.run_dir).as_posix()
    return succeeded(artifacts=[artifact(rel, "op_comparison")])


def stop_eval(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """判定是否已达停止准则。

    入：``context.task.params`` 需含 ``op`` 与 ``state``（各轮迭代状态，schema 见
    ``stop_condition_eval.py``）；支持 ``config``、``stop_conditions``（run 级采信
    开关，handlers 从 context.params 透传，物化成临时配置文件与默认值深合并）、
    ``round_no``、``edit_round``（落盘进 verdict 的纪元键）。
    出：成功时产物为 ``tuning/<op>/stop_verdict.json``，含脚本结论与
    ``state_sha256``/``edit_round`` 两个键控章。

    **停止准则由脚本判，不由提案判。** 它决定"还要不要再试一轮"，而这件事由提议方
    判定等于让它自己决定何时收手。``hardware_limit_evidence`` 即便由提案落盘，
    默认也只记录不终止——采信须 run 级 ``stop_conditions`` 配置显式开启。
    """
    params: dict[str, Any] = context.task.params
    base = _tuning_dir(deps, params)
    if base is None:
        return failed(
            "缺少算子名，无法定位调优产物目录——提案里带上 op 后重提",
            ERROR_CONTRACT,
        )
    state = params.get("state")
    if not isinstance(state, dict):
        return failed(
            "缺少迭代状态，无法判定停止准则"
            "——派发参数里带上 state（各轮迭代状态）后重提",
            ERROR_CONTRACT,
        )

    base.mkdir(parents=True, exist_ok=True)
    state_path = base / "stop_state.json"
    state_path.write_text(
        json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    output = base / "stop_verdict.json"
    args = ["--state", str(state_path), "--output", str(output)]
    if params.get("config"):
        args += ["--config", str(params["config"])]
    # run 级停止准则配置（handlers 从 context.params 透传）：物化成文件走
    # --config，脚本会与默认值深合并，故只需写要改的键。不在此处替人开任何
    # 开关——默认值就是"仅记录"
    stop_conditions = params.get("stop_conditions")
    if isinstance(stop_conditions, dict) and stop_conditions:
        config_path = base / "stop_config.json"
        config_path.write_text(
            json.dumps(
                {"stop_conditions": stop_conditions}, indent=2, ensure_ascii=False
            )
            + "\n",
            encoding="utf-8",
        )
        args += ["--config", str(config_path)]

    result = deps.scripts.run(
        OPS_SKILL,
        "stop_condition_eval.py",
        args,
        output_path=output,
        timeout_sec=params.get("timeout_sec", 300),
        log_path=base / "stop.log",
    )
    verdict = result.output
    if not isinstance(verdict, dict):
        return failed(f"停止准则未产出结论：{result.error_summary()}", ERROR_SCRIPT)

    # 盖上"这份结论判的是哪一份状态"：freeze 按 state_sha256 对账，翻轮或同轮
    # 重测后的旧 verdict 不再顶转移门（键控思想同拒收的 plan_sha256）
    verdict["state_sha256"] = om.state_digest(state)
    verdict["edit_round"] = int(params.get("edit_round") or 0)
    output.write_text(
        json.dumps(verdict, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    rel = output.relative_to(deps.run_dir).as_posix()
    return succeeded(
        artifacts=[artifact(rel, "op_stop_verdict")],
        metrics={"action": verdict.get("action"), "reason": verdict.get("reason")},
        evidence=[{"path": rel, "fields": ["action", "reason"]}],
    )


def _declared_review_materials(
    deps: ExecutorDeps, base: Path, edit_round: int
) -> list[str]:
    """收 edit.json materials 与 tuning_result artifacts 两面的声明路径（B'）。

    入：``deps`` 执行器依赖（仅取 run_dir 作锚）、``base`` 本算子的 tuning
    目录、``edit_round`` 当前编辑轮（edit.json 键控）。出：声明路径清单。

    只收声明、不做实存过滤——实存判断留给调用方（文件挪走的声明如实跳过，
    与缺省证据组「文件不在则跳过」同形态）。字符串项直收、带 path 键的字典
    项取其 path：tuning_result.artifacts 的两种登记形态都认。
    """
    items: list[str] = []
    for path, key in (
        (base / "rounds" / str(edit_round) / "edit.json", "materials"),
        (base.parent / "tuning_result.json", "artifacts"),
    ):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict) or not isinstance(data.get(key), list):
            continue
        for item in data[key]:
            if isinstance(item, str) and item:
                items.append(item)
            elif isinstance(item, dict) and isinstance(item.get("path"), str):
                items.append(item["path"])
    return items


def critic(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """同步调用独立审查，落 verdict。

    入：``context.task.params`` 需含 ``op``；支持 ``evidence``（传给审查者的证据
    路径列表，缺省按约定位置组装）、``timeout_sec``、``round_no``、``edit_round``
    （落盘进 verdict 的纪元键）。
    出：成功时产物为 ``tuning/<op>/critic.json``，含 ``verdict``、``rationale``
    与 ``edit_round`` 键控章。

    **拿不到结论按 reject 落盘，而不是判任务失败。** 没有 verdict 时 OT-8 不放行，
    若此处判失败，表现会变成"任务失败"而非"审查未通过"——两者的处置完全不同。

    审查者经 ``deps.critic`` 注入；未注入时如实落 ``reject`` 并说明原因——**这不是
    降级放行，而是降级拦截**：无人审查时默认不合入。
    """
    params: dict[str, Any] = context.task.params
    base = _tuning_dir(deps, params)
    if base is None:
        return failed(
            "缺少算子名，无法定位调优产物目录——提案里带上 op 后重提",
            ERROR_CONTRACT,
        )

    edit_round = int(params.get("edit_round") or 0)
    evidence = params.get("evidence")
    if not isinstance(evidence, list) or not evidence:
        evidence = [
            str(base / name)
            for name in ("comparison.md", "bound.json")
            if (base / name).is_file()
        ]
        # 单变量归因的验材（真机 1.95 round 2 critic 三缺之首）：评审指导要求
        # 验「改动是否单变量、范围与机制是否一致」，但默认证据包此前不带
        # patch diff——审查者想验也没料，只能按「证据缺失」拒。三缺里两缺是
        # 控制面没给料，不是调优者没交。带当前编辑轮的 patch（多轮编辑最后
        # 落盘者赢，审的是收口这轮），文件不在则跳过——无 patch 的旧形态
        # 保持原两组件，不因缺这一份而整个拒收
        patch_path = base / "rounds" / str(edit_round) / "patch.diff"
        if patch_path.is_file():
            evidence.insert(0, str(patch_path))

    # 审查补充材料双声明面（B'，第五案）：redirect 补证材料此前只能旁挂自由
    # 文本——写侧在 edit.json 里写「供重审直接取用」、读侧证据面只组装
    # 结构件，应答永远到不了审查者（27B r002 redirect #2 实锤「写×读不相交」）。
    # 两个结构化声明源、同一判据＝实存才收（缺件跳过、不整拒）：edit.json 的
    # materials 键（随 op.edit 提交声明、提交门已校验实存，此处防提交后挪走）
    # 与 tuning_result.json 的 artifacts 键（收口申报面、收口后重审场景）。
    # 显式给 evidence 的调用同样认——声明面与证据清单是并集不是替换
    for rel_material in _declared_review_materials(deps, base, edit_round):
        material_path = deps.run_dir / rel_material
        if material_path.is_file():
            evidence.append(str(material_path))

    reviewer = getattr(deps, "critic", None)
    if reviewer is None:
        payload = {
            "verdict": "reject",
            "rationale": "未接入独立审查者——无人审查时默认不合入，不是降级放行",
            "evidence": evidence,
            "timed_out": False,
        }
    else:
        raw_timeout = params.get("timeout_sec", CRITIC_TIMEOUT_SEC)
        timeout_sec = None if raw_timeout is None else float(raw_timeout)
        try:
            answer = reviewer(evidence, timeout_sec)
        except TimeoutError:
            answer = {
                "verdict": "reject",
                "rationale": "审查调用超时，按 reject 处理",
                "timed_out": True,
            }
        except Exception as exc:
            answer = {
                "verdict": "reject",
                "rationale": f"审查调用失败（{type(exc).__name__}: {exc}），按 reject 处理",
                "timed_out": False,
            }
        payload = {
            "verdict": str((answer or {}).get("verdict") or "reject"),
            "rationale": (answer or {}).get("rationale") or "",
            "evidence": evidence,
            "timed_out": bool((answer or {}).get("timed_out")),
        }
    if payload["verdict"] not in CRITIC_VERDICTS:
        payload["rationale"] = (
            f"审查返回了词表外的结论 {payload['verdict']!r}，按 reject 处理；"
            f"原说明：{payload['rationale']}"
        )
        payload["verdict"] = "reject"

    # 审查结论属于某一轮：盖上轮次，freeze 对账——翻轮后旧 verdict 不顶 OT-8
    payload["edit_round"] = edit_round

    base.mkdir(parents=True, exist_ok=True)
    (base / "critic.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    rel = (base / "critic.json").relative_to(deps.run_dir).as_posix()
    return succeeded(
        artifacts=[artifact(rel, "op_critic")],
        metrics={"critic_verdict": payload["verdict"]},
        evidence=[{"path": rel, "fields": ["verdict", "rationale"]}],
    )


# ---------------------------------------------------------------- 内部


def _read_json(path: Path) -> dict[str, Any] | None:
    """入：``path`` 文件路径。出：解析后的对象；不可读时为 None。"""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def register(registry: Any, deps: ExecutorDeps) -> None:
    """入：``registry`` 执行器注册表、``deps`` 共用依赖。出：无（登记本模块的动作）。"""
    registry.register("op.baseline", lambda ctx: baseline(ctx, deps))
    registry.register("op.msopprof", lambda ctx: msopprof(ctx, deps))
    registry.register("op.bound_analyze", lambda ctx: bound_analyze(ctx, deps))
    registry.register("op.caller_scan", lambda ctx: caller_scan(ctx, deps))
    registry.register("op.accuracy", lambda ctx: accuracy(ctx, deps))
    registry.register("op.perf", lambda ctx: perf(ctx, deps))
    registry.register("op.delta_report", lambda ctx: delta_report(ctx, deps))
    registry.register("op.stop_eval", lambda ctx: stop_eval(ctx, deps))
    registry.register("op.critic", lambda ctx: critic(ctx, deps))
