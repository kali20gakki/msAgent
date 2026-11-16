"""产物契约测试：每个被门禁读取的产物都必须有产出方。

这类缺陷在真机联调里反复出现，且单元测试全绿而实机必阻塞：

| 产物 / 输入 | 读取方 | 曾缺的产出方 | 真机后果 |
|---|---|---|---|
| `model_path_exists` 等 | PF-2/3/5 | 无（仅测试注入） | 预检必阻塞 |
| `service_lease.json` | BL-5 | 无 | 基线永不通过 |
| `profile_manifest.json` | PR-1/4/5 | 无 | 采集→归因不可达 |

共同病根是**测试直接注入门禁输入，绕过了产出环节**。本文件从另一侧检查：枚举
门禁实际读取的键，断言它们在非注入路径下确有来源——要么由某个执行器写入产物，
要么由协调器在冻结判定输入时注入运行期事实。

新增门禁时若忘了实现产出方，这里会失败；而逐个阶段的用例不会。
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import pytest

from msagent.tuner_orchestrator.executors import profiling, report
from msagent.tuner_orchestrator.phases import predicates

SRC = Path(__file__).resolve().parents[3] / "src" / "msagent" / "tuner_orchestrator"

# 协调器在每 tick 冻结判定输入时注入的运行期事实——它们不来自磁盘产物，故不要求
# 有执行器产出方。来源见 coordinator._freeze。
#
# **本清单是豁免，必须保持最小。** 批次 7 之前这里曾列着 ``op_converged`` /
# ``comparison_present`` / ``op_gain_above_threshold`` / ``effective_verified`` /
# ``redeploy_applied`` 等九项，注释写的是"由 AI 会话在交接阶段产出，或由协调器按运行期
# 状态注入"——而两者**实际都没有产出它们**。于是第一维契约检查被这条注释绕过，
# OPERATOR_TUNING 与 REDEPLOY 两个交接阶段的出口谓词恒不放行，交接出去的 run 回不来。
# 教训：豁免项必须指名道姓说清产出点在哪一行代码，说不出的就不是豁免、是缺产出方。
COORDINATOR_INJECTED = {
    "service_healthy", "intent_mode", "completed_kinds",
    "run_dir_exists", "phase", "round_no",
    "input_request_exhausted", "service_preempted", "baseline_retry_count",
    "profile_retry_count", "profile_num_prompts_ok",
    "artifact_tamper", "effective_undecidable", "env_blocking",
    "domain_registry_active", "domain_registry_errors", "domain_next_phase",
    "domain_state", "kernel_impl_agent", "kernel_agent_result",
    "kernel_agent_invocation_no", "remaining_budget_s",
    "kernel_min_run_window_s", "kernel_max_rounds",
}



def gate_inputs() -> set[str]:
    """出：各阶段出口谓词实际读取的输入键集合。

    以源码文本提取 ``inputs.get("x")`` 与 ``inputs["x"]``——比维护一份手写清单
    可靠，新增门禁时自动纳入。
    """
    source = (SRC / "phases" / "predicates.py").read_text(encoding="utf-8")
    keys = set(re.findall(r'inputs\.get\(\s*"([a-z0-9_]+)"', source))
    keys |= set(re.findall(r'inputs\[\s*"([a-z0-9_]+)"\s*\]', source))
    return keys


def frozen_inputs() -> set[str]:
    """出：``freeze_predicate_inputs`` 从磁盘产物算出的输入键集合。"""
    source = inspect.getsource(predicates.freeze_predicate_inputs)
    return set(re.findall(r'inputs\[\s*"([a-z0-9_]+)"\s*\]\s*=', source))


def test_every_gate_input_has_a_source():
    """每个门禁读取的输入，都应有来源：冻结产物、或协调器注入。

    漏掉产出方时该输入恒为假，对应门禁永不通过，而单元测试因直接注入而看不出。
    """
    unsourced = gate_inputs() - frozen_inputs() - COORDINATOR_INJECTED
    assert not unsourced, (
        f"以下门禁输入无来源（既不由 freeze 从产物算出，也不在协调器注入清单内）："
        f"{sorted(unsourced)}。新增门禁时须同时实现产出方，否则该门禁永不通过"
    )


@pytest.mark.parametrize(
    "artifact_path",
    [
        "baseline/resolved.json",
        "baseline/preflight_report.json",
        "baseline/baseline.json",
        "baseline/service_lease.json",
        "baseline/e2e/perf_summary.json",
    ],
)
def test_gate_read_artifacts_have_writers(artifact_path):
    """门禁读取的关键产物都有执行器写出。

    逐项列出而非自动推导：这些路径是阶段门禁的硬依赖，值得显式钉住——其中
    service_lease.json 与 preflight_report.json 都曾因无产出方而使对应门禁恒假。
    """
    sources = "\n".join(
        (SRC / name).read_text(encoding="utf-8")
        for name in (
            "executors/env.py",
            "executors/benchmark.py",
            "executors/report.py",
            "executors/profiling.py",
        )
    )
    sources += (SRC / "resources" / "service.py").read_text(encoding="utf-8")
    tail = artifact_path.rsplit("/", 1)[-1]
    assert tail in sources, f"{artifact_path} 被门禁读取，但没有任何执行器写出它"


def test_profile_manifest_is_written_by_validate():
    """采集口径清单由 profile.validate 写出。

    PR-1/PR-4/PR-5 全部取自该文件，缺产出方会使 PROFILE → E′ 不可达
    （15 个任务全成功而阶段判阻塞的现场形态）。
    """
    source = inspect.getsource(profiling.validate)
    assert "profile_manifest.json" in source
    assert "window_seconds" in source
    assert "code_state_matches" in source


def test_frozen_inputs_cover_all_gate_prefixes():
    """各阶段门禁的输入前缀都有对应的冻结逻辑。

    按前缀粗粒度检查，用于发现"整组输入都没实现"的情形——逐键检查由
    test_every_gate_input_has_a_source 负责。
    """
    produced = frozen_inputs() | COORDINATOR_INJECTED
    for prefix in ("intent_", "resolved_", "baseline_", "profile_", "round_"):
        matching = {key for key in gate_inputs() if key.startswith(prefix)}
        if not matching:
            continue
        assert matching & produced, f"前缀 {prefix} 的门禁输入无任何来源"


# ---------------- 第二维：产出任务须在门禁判终态前有机会被调度 ----------------
#
# 第一维查"产物有没有产出方"，但产出方存在却永远不被调度时同样死锁：产物由某
# 任务写出，而缺该产物的门禁在该任务被调度前就判了终态阻塞 → 任务永不执行 →
# 产物永不出现。真机实测 PROFILE 即如此（15 个任务全成功，阶段判阻塞）。
#
# 本维对每个阶段断言：当该阶段的必经任务尚未全部执行时，出口谓词不得返回终态
# 阻塞——应返回 None（停留）或正常迁移。

PHASE_REQUIRED_KINDS = {
    "PREFLIGHT": (
        "env.resolve",
        "env.preflight_check",
        "env.check_aisbench",
        "env.versions",
    ),
    "BASELINE": (
        "service.start",
        "bench.perf",
        "bench.aggregate",
        "report.baseline_summary",
    ),
    "PROFILE": ("profile.plan", "profile.collect", "profile.parse", "profile.validate"),
}


@pytest.mark.parametrize("phase", sorted(PHASE_REQUIRED_KINDS))
def test_phase_does_not_block_before_its_tasks_run(phase):
    """必经任务尚未执行时，出口谓词不得判终态阻塞。

    以"该阶段一个任务都没跑过、产物全缺"为输入——这正是刚进入该阶段的状态。
    此时判阻塞即死锁：产物要靠任务写，任务要靠下一 tick 排，而阻塞使没有下一 tick。
    """
    from msagent.tuner_orchestrator.phases import model as pm

    decision = predicates.decide_next_phase(
        {
            "phase": phase,
            "round_no": 1,
            "run_dir_exists": True,
            "completed_kinds": [],  # 本阶段尚未执行任何任务
        }
    )
    if decision is None:
        return  # 停留，正确
    assert decision.target != pm.BLOCKED, (
        f"{phase} 在自身任务尚未执行时就判了阻塞：{decision.detail}。"
        f"产物由本阶段任务写出，此时阻塞会使这些任务永不被调度（死锁）"
    )


@pytest.mark.parametrize("phase,kinds", sorted(PHASE_REQUIRED_KINDS.items()))
def test_phase_may_block_after_tasks_ran(phase, kinds):
    """必经任务都执行过而产物仍缺时，允许判阻塞——那才是真故障。

    与上一条成对：区分"没做"与"做了但失败"，两者的正确反应相反。
    """
    decision = predicates.decide_next_phase(
        {
            "phase": phase,
            "round_no": 1,
            "run_dir_exists": True,
            "completed_kinds": list(kinds),
        }
    )
    # 不强求一定阻塞（有的阶段靠别的输入判定），只要求不会因此崩溃
    assert decision is None or decision.target is not None


def test_profile_waits_for_validate_then_blocks():
    """PROFILE 的死锁回归：清单缺失时先停留，validate 跑过仍缺才阻塞。"""
    from msagent.tuner_orchestrator.phases import model as pm

    base = {
        "phase": "PROFILE",
        "round_no": 1,
        "run_dir_exists": True,
        "profile_window_seconds": 30,
        "profile_loads": {"decode_128": True, "prefill_2048": True},
        "profile_loads_ok": 2,
        "profile_code_state_matches": True,
        "profile_manifest_present": False,
    }
    # validate 未执行 → 停留，等下一 tick 把它排上
    assert predicates.decide_next_phase({**base, "completed_kinds": []}) is None

    # validate 执行过而清单仍缺 → 真的写入失败，判阻塞
    decision = predicates.decide_next_phase(
        {**base, "completed_kinds": ["profile.validate"]}
    )
    assert decision is not None and decision.target == pm.BLOCKED
    assert "写入失败" in decision.detail


def test_profile_cleans_before_collecting():
    """采集清理先于采集任务，以免阶段迁移跳过清理。"""
    from msagent.tuner_orchestrator.phases import handlers
    source = inspect.getsource(handlers._profile)
    assert source.index("profile.cleanup") < source.index("profile.collect")


def test_bench_lock_covers_throughput_caliber():
    """口径锁定须覆盖决定吞吐可比性的参数。

    缺任一项，改了它都会使两轮数字不可比而 EV-1 看不出来。
    """
    resolved = {
        "aisbench_args": {
            "host": "127.0.0.1",
            "port": 8000,
            "model_name": "demo",
            "model_path": "/models/demo",
            "perf": {
                "num_prompts": 48,
                "batch_size": 4,
                "input_len": 128,
                "output_len": 32,
                "seed": 0,
                "temperature": 0,
            },
        }
    }
    lock = report.build_bench_lock(resolved)
    for key in report.CALIBER_KEYS:
        assert key in lock, f"bench_lock 缺 {key}——改了它吞吐即不可比，而门禁看不出"
    assert lock["batch_size"] == 4, "压测参数在嵌套 perf 段内，须展开后取"
    assert lock["metric"] == "output_throughput", "指标名须锁定：换指标即换了量"


def test_bench_lock_rejects_configs_without_caliber():
    """口径参数缺失时基线摘要判失败，不允许锁出一个守不住东西的 bench_lock。"""
    lock = report.build_bench_lock({"aisbench_args": {"model_name": "demo"}})
    missing = [key for key in report.CALIBER_KEYS if key not in lock]
    assert missing, "该配置本就缺口径参数"
    # baseline_summary 应据此判失败而非写出一份空锁
    source = inspect.getsource(report.baseline_summary)
    assert "CALIBER_KEYS" in source, "基线摘要须校验口径字段齐备"


# ------------------------------------------------- 注入点的"未注入时行为"
#
# 这一层来自一个提问：为什么测试要植入正式代码，而不是单独以用例形式存在。查下来
# 注入点有三种，正当性完全不同：
#
#   真实可用  未注入时真的去做那件事（``http_post`` 默认即真实现、``service_probe``
#             未注入时直接查健康端点）——假如用例全删掉它也该存在，故正当。
#   明确拦住  未注入时拒绝放行（``critic`` 未注入时落 reject）——注入点本身正当，
#             但"生产里谁来注入"是另一个必须有答案的问题。
#   静默降级  未注入时跳过一步、还报成功——**不正当**。它制造"这步做过了"的假象，
#             而用例里注入之后看到的是另一条生产永不经过的分支。
#
# 机制上这件事是这样发生的：注入点能让用例变绿，而用例一绿，"去把真实产出方建起来"
# 的压力就消失了。所以判据不能是"有没有被赋值"，而要是"未注入时它干什么"。

# 每个注入点的未注入时行为。放在用例里而非源码注释里，是因为它要能被机械核对：
# 新增一个注入点而不在此声明，下面那条用例会红。
# 三个合法取值；``silent_skip``（未注入就跳过一步还报成功）**不在其中**，这正是
# 这张表要拦的东西。
ABSENT_BEHAVIOUR: dict[str, str] = {
    # __post_init__ 里就把真实现装上
    "http_post": "real_default",
    # 回灌执行器的冒烟请求（要读响应体取 model id）：构造时装真实现
    # （resources/http.request_json）。与 http_post 分开而非合成一个通道——后者
    # 被采集时序的用例大量注入，改签名会牵动一批既有用例
    "http_json": "real_default",
    # 未注入时在调用点直接查健康端点（base.py::service_ok 的 else 分支）
    "service_probe": "real_fallback",
    "critic": "blocks",
    # 未注入时审查执行器落 reject，由 OT-8 拦住——降级拦截而非降级放行
    # （rollback 的 ``probe`` 曾在此声明 real_fallback——批次 6 删掉了这个参数：
    # 它是"可选项制造假象"的老形状，用例注入假件看到的是生产永不经过的分支；
    # 复验改为执行器自己去量，与 redeploy 三层验证同一套观测。）
}
ALLOWED_ABSENT_BEHAVIOURS = frozenset({"real_default", "real_fallback", "blocks"})


def callable_task_params() -> set[str]:
    """出：执行器里以 ``callable()`` 消费的任务参数名。

    这类参数与 ``ExecutorDeps`` 的字段是同一类东西（可注入依赖），只是经任务参数
    传递，故两者共用一张"未注入时行为"声明表。
    """
    found: set[str] = set()
    for path in (SRC / "executors").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for variable, key in re.findall(r'(\w+)\s*=\s*params\.get\(\s*"(\w+)"', text):
            if re.search(rf"callable\(\s*{variable}\s*\)", text):
                found.add(key)
    return found


def test_injection_points_declare_their_absent_behaviour():
    """每个可注入依赖都要声明"没人注入时它干什么"。

    漏声明即红。这条拦的是"加个口子让用例绿掉，而生产路径上那件事没人做"——
    真机查出的审查门禁（``critic`` 全仓无产出方，故算子调优阶段永远走不完）正是
    这么来的，而它当时在用例里是绿的。
    """
    import dataclasses
    import typing

    from msagent.tuner_orchestrator.executors.base import ExecutorDeps

    hints = typing.get_type_hints(ExecutorDeps)
    injectable = {
        f.name
        for f in dataclasses.fields(ExecutorDeps)
        if "Callable" in str(hints.get(f.name, ""))
    }
    undeclared = injectable - set(ABSENT_BEHAVIOUR)
    assert not undeclared, (
        f"注入点未声明未注入时的行为：{sorted(undeclared)}。"
        "三种取值：real_default（构造时装真实现）/ real_fallback（调用点有真回落）/ "
        "blocks（拒绝放行）。**不接受静默降级。**"
    )
    stale = set(ABSENT_BEHAVIOUR) - injectable - callable_task_params()
    assert not stale, f"声明了已不存在的注入点：{sorted(stale)}"


def test_callable_params_declare_their_absent_behaviour():
    """以 ``callable()`` 消费的任务参数也要声明"没人给时它干什么"。

    **可调用对象无法经命令行或控制态传递**（前者是字符串、后者是 JSON），所以这类
    参数只有同进程的调用方能给。于是很容易出现"只有用例会给"的局面，而那条生产
    路径走的是另一个分支。

    实例：``rollback.execute`` 的 ``probe``（采集真机实际状态）原先不给就跳过校验，
    还在指标里写"跳过"——**制造了"回退会自我校验"的假象**，而用例里给了 probe 之后
    看到校验正常工作。批次 3 建起真实观测器之后它才成为合法的覆盖口。

    这条拦的是取值 ``silent_skip``：它不在允许集合里，故新加一个"不给就跳过"的钩子
    必须在这张表里写下来，而写下来就会被这条断言拒绝。
    """
    undeclared = callable_task_params() - set(ABSENT_BEHAVIOUR)
    assert not undeclared, f"可调用任务参数未声明未注入时的行为：{sorted(undeclared)}"
    bad = {
        name: value
        for name, value in ABSENT_BEHAVIOUR.items()
        if value not in ALLOWED_ABSENT_BEHAVIOURS
    }
    assert not bad, (
        f"不接受的未注入时行为：{bad}。"
        "静默跳过一步还报成功，会让一个未完成的功能看起来像完成了"
    )


def test_resolved_config_reads_have_producers():
    """凡从 ``resolved`` 读的键，解析脚本必须真的产出它。

    **这是第三道扫描缝。** 前两条查的是谓词的 ``inputs.get`` 与规划器的
    ``context.params.get``，第三条（上一次补的）查规划器的 ``context.inputs.get``
    ——而 ``resolved`` 这一类谁都没查。

    缝里躺着两个键：

    * ``soc`` —— 规划器读它传给 ``op.baseline``，而解析脚本从不产出。**我上一次"修"
      这个孤儿时，把它从一个没有产出方的地方（run 级参数）挪到了另一个没有产出方的
      地方（resolved）**，而两处都不报错，于是它恒为 None。
    * ``torch_npu_python`` —— 控制面读它以固定解释器，而解析脚本只透传 DEFAULTS 里的
      键，于是配置里写了也到不了控制面。真机的表现是 PF-9 只能靠探测兜过去
      （"python_probed 首选候选一次命中"），而文档里承诺的"配置固定"从未生效。

    判据取自解析脚本的 ``DEFAULTS``（它是产出方，键集由它定）加上它另行拼装的几段。
    """
    resolver = next(
        (SRC.parent.parent.parent / "skills").rglob("resolve_e2e_config.py"), None
    )
    assert resolver is not None, "找不到解析脚本——它是 resolved.json 的产出方"
    produced = set(re.findall(r'"([a-z_]+)":', resolver.read_text(encoding="utf-8")))

    reads: set[str] = set()
    for path in list(SRC.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        reads |= set(
            re.findall(r'resolved(?:\s*or\s*\{\})?\s*\)?\.get\(\s*"([a-z_]+)"', text)
        )
        reads |= set(
            re.findall(r'context\.resolved\s*or\s*\{\}\)\.get\(\s*"([a-z_]+)"', text)
        )
        # ``_resolved_value(deps, "key")`` 是同一条读取的间接形态（双仓选树
        # 引入）——漏扫它会让 ``vllm_root`` 这类键的产出方契约形同虚设
        reads |= set(
            re.findall(r'_resolved_value\(\s*\w+,\s*"([a-z_]+)"', text)
        )

    orphans = sorted(reads - produced)
    assert not orphans, (
        f"从 resolved 读取但解析脚本不产出的键：{orphans}。"
        "这类键恒为 None，而读它的那段代码不会报错——只会静默地少做一件事"
    )
