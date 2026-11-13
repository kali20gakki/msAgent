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

from msagent.tuner_orchestrator.executors import benchmark, env, profiling, report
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
    # coordinator._freeze 显式注入这五项
    "service_healthy",
    "intent_mode",
    "approval_satisfied",
    "candidates_remaining",
    "completed_kinds",  # 区分"该步未执行"与"执行过但产物缺失"
    # freeze_predicate_inputs 自身算出（非产物派生）
    "run_dir_exists",
    "phase",
    "round_no",
    # 尚未实现的阶段的输入。它们的产出方随对应阶段落地，落地前列在此处是**已知缺口**，
    # 不是设计豁免——见落地计划 P1.6 的"尚未验证"清单。
    "external_deliverable_validated",  # 旁路：用户自带 ascend_pt 交付件
    "input_request_exhausted",  # IN-4 向用户索取输入的次数
    "service_preempted",  # 共享集群卡被抢占
    "baseline_retry_count",
    "profile_retry_count",
    "profile_num_prompts_ok",
    # rollback_done / rollback_executed / rollback_verified 曾在此列（声明成
    # "协调器注入"而协调器从未注入——成功回退也走不出 ROLLBACK 阶段）。现在
    # rollback.execute 落 state/rollback-N.json、freeze 读出，三键移出缺口清单
    # 自此受本契约覆盖；勿再列回。
    # DE-2：回退/保留指令是否已执行，由协调器在派发回退任务后注入。默认为真，
    # 故缺注入不会误拦——但仍列出以表明来源明确。
    "directive_executed",
    # 本轮登记产物里内容与登记摘要不符的那些，由 Coordinator._verify_round_artifacts
    # 注入（PolicyGate 第三层）。它只能在协调器算：谓词是纯函数，而比对要读磁盘。
    "artifact_tamper",
    # 生效态无法判定（patch 半应用）的说明，由 Coordinator._effective_undecidable
    # 从 state/effective_reconcile.json 读出注入。对账在校准里一个 tick 做一次
    # （要跑 git 与算摘要），判定只读结论。
    "effective_undecidable",
    # 环境硬阻塞条件，由 Coordinator._env_blocking 从 state/health.json 读出注入。
    # 采样本身在 Reconciler 里一个 tick 一次（要起 npu-smi 子进程），冻结只读快照。
    "env_blocking",
    # 迭代状态（rounds[] 读数与精度、goal 口径）：coordinator._freeze 的
    # MIXED_PHASES 分支经 _OP_PLANNER_KEYS 白名单注入（产出方 om.freeze_op_inputs
    # 组装 op_iteration_state），产出点真实在场。① 保底回桌的 ESCORT 分叉是谓词侧
    # 首个消费方——判「历史轮曾达标」须读它，而不读的保底判据就只剩 detail 文本
    "op_iteration_state",
    # 子状态机游标：同一注入通道（_OP_PLANNER_KEYS 白名单）——产出方
    # coordinator._op_facts 读 state/op-r{N}.json（协调器单写：_advance_op_state
    # / _write_op_state），产出点真实在场。判弃即收口（B①）是谓词侧第二个
    # 消费方：REJECT 终态×结论 schema 全过即收口转次候选——此前只归规划器
    # （pending_proposal）
    "op_state",
    # 审查结论两键（第六案接线，11-02）：同一注入通道（_OP_PLANNER_KEYS 白名单）
    # ——产出方 om.freeze_op_inputs 的 critic 段从 round-N/tuning/<op>/critic.json
    # 读（critic 执行器单写：覆盖写、verdict/rationale 全文、edit_round 键控）。
    # critic_verdict 是键控版（OT-8 判据、edit_round 对上才落，此前从未接到
    # 阶段级门上——申报面顶着，serial 6 实锤）；critic_latest_verdict 是非键控
    # 历史事实键（保底窗 D'-扩吃它判「redirect 在案」）。申报值已改落
    # declared_critic_verdict（frozen_inputs 覆盖），判定键不再有第二个写入方
    "critic_verdict",
    "critic_latest_verdict",
    # 折算参数在场事实（115修 A → 结构口刀）：coordinator._freeze 显式注入，
    # 经 handlers.effective_projection_params（显式段优先、盘上推算兜底）与
    # handlers._e2e_validate 的派发条件单源。EV-4 谓词据它分「双缺席＝BLOCKED
    # 报人」与「参数在场而报告不在＝任务失败环」两态
    "projection_params_present",
    # 域路由三键：coordinator._domain_routing_keys（注册件
    # 直读、在场不合法＝errors 非空＋active 假）经 _freeze 注入非域相位
    # （G_PLAN/DECIDE 的域接手面）；注册件缺席＝None 整组不注入（老
    # run 退化形）。谓词侧消费：DOMAIN_HANDOFF 改道与 BLOCKED_DOMAIN_REGISTRY
    # 具名停车
    "domain_registry_active",
    "domain_registry_errors",
    "domain_next_phase",
    # 域子状态（SB2 ⑧）：域相位不走通用键湖——coordinator._freeze 对域相位
    # 分派 dm.freeze_domain_inputs（单 IO 点），domain_state 从
    # state/domain-r{N}.json 读出。谓词侧消费：子状态未到 CONTROL 恒 None
    # （「派什么」归子状态机派发表、相位层不越权）
    "domain_state",
    # KERNEL impl=agent（P0）：coordinator._freeze 对 E_PRIME_REPROFILE 注入
    # ——kernel_impl_agent 读注册件 impl 键（Coordinator._kernel_impl_is_agent）；
    # kernel_agent_result 读本次调用工作区的 kernel_result.json（外部 agent
    # 的恰一次交卷，None＝尚未交卷）。谓词侧消费：_e_prime_reprofile 按
    # kernel_impl_agent 分派 _kernel_agent_decide，后者读 kernel_agent_result
    # 判 close／域接手／reloop
    "kernel_impl_agent",
    "kernel_agent_result",
    # 槧位级外闸（P1·1112 档 §7）：同一 E_PRIME_REPROFILE 注入面补三键——
    # kernel_agent_invocation_no（Coordinator._slot_invocation_count，
    # 槧位调起数，decay/max_rounds 两闸的键）、remaining_budget_s（复用
    # Coordinator._domain_disposable_budget_s，与域面同一预算口径）、
    # kernel_min_run_window_s／kernel_max_rounds（注册件/run 参数直读）。
    # 谓词侧消费：_kernel_agent_decide 转手 dm.reloop_gates
    "kernel_agent_invocation_no",
    "remaining_budget_s",
    "kernel_min_run_window_s",
    "kernel_max_rounds",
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


def executor_written_paths() -> set[str]:
    """出：各执行器声明会写出的 run 内相对产物路径（含形如 ``round-N`` 的模式）。"""
    written: set[str] = set()
    for module in (env, benchmark, profiling, report):
        source = inspect.getsource(module)
        # artifact("x/y.json", ...) 与 f-string 形式的相对路径
        written |= set(re.findall(r'artifact\(\s*"([^"]+)"', source))
        written |= set(re.findall(r'artifact\(\s*f"([^"]+)"', source))
        # 直接写盘的路径常量
        written |= set(
            re.findall(r'"((?:baseline|state|round-[^"/]*)/[^"]+\.json)"', source)
        )
    return written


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
    "E2E_VALIDATE": ("bench.perf", "bench.aggregate", "report.round_summary"),
    "DECIDE": ("decide.evaluate",),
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


# ------------- 第三维：阶段的必经任务都要有机会执行，不被迁移抢先 -------------
#
# 与第二维对称。第二维防死锁（门禁在产出任务前判终态阻塞 → 任务永不执行）；
# 本维防"末位任务被迁移抢先"：最后一个任务执行完的那个 tick 门禁即全通、阶段当即
# 迁走，排在它之后的任务永远等不到自己的 tick。
#
# 真机实测 profile.cleanup 即如此——从未执行过，而单卡原始数据可达数 GB。
# 这类缺陷不报错、不阻塞，只是某个动作静默地从不发生。


def plan_sequence(phase: str, kinds: tuple[str, ...]) -> list[str]:
    """入：``phase`` 阶段、``kinds`` 该阶段的必经任务类型。
    出：按"每完成一个就重新规划"推出的实际执行序列。

    以假进度推演规划器的输出，不启动协调器——本维检查的是规划顺序这一结构性质。
    """
    from msagent.tuner_orchestrator.phases import handlers

    class _Store:
        """最小化的进度来源：只回答"哪些类型已成功"。"""

        def __init__(self) -> None:
            self.done: list[str] = []
            self.run_dir = Path(".")
            self._next_seq = 0

        def tasks_by_state(self, state: str) -> list[dict]:
            if state != "succeeded":
                return []
            return [{"kind": kind, "phase": phase, "round_no": 1} for kind in self.done]

        def tasks_by_round(self, round_no: int) -> list[dict]:
            return []

        def next_task_seq(self, round_no: int) -> int:
            # 预留计数器的假件（11-08 件2）：单调即可，这里不验唯一性
            self._next_seq += 1
            return self._next_seq

        def task_metric(self, task_id: str, key: str):
            return None

    store = _Store()
    sequence: list[str] = []
    for _ in range(len(kinds) * 3):
        context = handlers.PlanContext(
            store,  # type: ignore[arg-type]
            phase=phase,
            round_no=1,
            inputs={"service_healthy": True, "serve_pid_present": True},
            resolved={},
            params={"candidates_remaining": 0},
        )
        planned = handlers.plan_tasks(context)
        if not planned:
            break
        kind = planned[0].kind
        sequence.append(kind)
        store.done.append(kind)
    return sequence


def test_profile_cleans_before_collecting():
    """清理排在采集前，使其必然获得执行机会。

    排在队尾时，校验执行完的那个 tick 阶段即迁走，清理永远等不到自己的 tick。
    它删的是若干轮之前的数据，放队首语义相同且必然执行。
    """
    sequence = plan_sequence("PROFILE", ("profile.cleanup", "profile.plan"))
    assert sequence, "PROFILE 应能规划出任务"
    assert sequence[0] == "profile.cleanup", (
        f"清理须排在采集前，实际序列：{sequence}。排在队尾会被阶段迁移抢先，"
        f"导致原始数据永不清理"
    )


@pytest.mark.parametrize("phase", ["PREFLIGHT", "BASELINE", "PROFILE", "CLOSE"])
def test_no_task_is_planned_after_the_phase_can_exit(phase):
    """阶段能迁移之后不应还有待规划的任务。

    规划序列的最后一个任务执行完时，门禁通常即全通、阶段迁走；若其后仍有任务，
    它们永远不会执行。本维以"规划序列是否收敛"间接检查：收敛即说明没有排在
    可迁移点之后的任务。
    """
    required = PHASE_REQUIRED_KINDS.get(phase, ())
    sequence = plan_sequence(phase, required or ("x",))
    # 序列长度应有限且不含重复的尾部（重复意味着规划不收敛）
    assert len(sequence) == len(set(sequence)) or phase == "BASELINE", (
        f"{phase} 的规划序列有重复项：{sequence}——"
        f"除按轮重复的度量任务外，重复说明规划未收敛"
    )


# ------------- 第四维：产出的内容是否足以支撑门禁声称要守的语义 -------------
#
# 前三维查的是"有没有"与"何时有"，本维查"够不够"。真机实测：EV-1 的逐字段比对
# 逻辑正确、产出方也存在，但 bench_lock 只写了模型标识，压测参数一个都没进锁
# ——batch_size 由 4 改 16 吞吐天差地别而门禁照样放行。门禁结构完好却守不住它
# 要守的东西。
#
# 这一维难以普遍自动化（要为每个门禁声明其语义），但对"口径锁定"这类有明确语义
# 的产物可以直接钉住字段集。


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


def test_round_summary_records_bench_lock():
    """轮次摘要须记录本轮口径，否则 EV-1 取不到比对对象。

    此前 round-N.json 没有这一段，意味着 E2E_VALIDATE 一旦走到就判不可比——
    真机尚未走到该阶段，故第一维的"有产出方"检查也没能发现。
    """
    source = inspect.getsource(report.round_summary)
    assert "bench_lock" in source
    assert "build_bench_lock" in source, "须与基线侧用同一套构造，避免两处漂移"


def test_bench_lock_comparison_reports_differing_fields():
    """口径不一致时须指出是哪个参数变了，而非只给布尔。"""
    match, mismatches = predicates._bench_lock_diff(
        {"bench_lock": {"batch_size": 4, "num_prompts": 48}},
        {"bench_lock": {"batch_size": 16, "num_prompts": 48}},
    )
    assert match is False
    assert any("batch_size" in item for item in mismatches)
    assert any("4" in item and "16" in item for item in mismatches), "须给出前后取值"


# -------------- 第五维：交接阶段的校验失败须可被外部观测 --------------
#
# 前四维都在机器与机器之间；本维在人机边界上。交接以"产物即信号"驱动，而信号只
# 有通过与不通过两态时，AI 会话写了一份差几个字段的产物只会反复看到"仍在等你"。
# 真机实测：27 条校验错误算出后被丢弃，命令行与事件流里一个字都没有。
#
# 机器之间断掉的反馈可以靠日志追；这里断掉的是给 AI 会话的反馈，它没有日志可查。


def test_every_handoff_phase_declares_its_product():
    """每个交接阶段都要声明期望产物，否则无从告知对方该交什么。"""
    from msagent.tuner_orchestrator.phases import handlers, handoff

    declared = set(handoff.HANDOFF_PRODUCTS)
    assert handlers.HANDOFF_PHASES <= declared, (
        f"交接阶段 {sorted(handlers.HANDOFF_PHASES - declared)} 未声明期望产物——"
        "交接提示将只说由 AI 会话接管，不告知该交什么"
    )


def test_handoff_products_with_schema_have_error_channel():
    """有 schema 校验的交接产物，其错误键须真实存在于冻结输入中。

    错误清单算出来却没有键可取，等于没有反馈通道。
    """
    from msagent.tuner_orchestrator.phases import handoff

    available = frozen_inputs()
    for phase, (_, error_key, _validator) in handoff.HANDOFF_PRODUCTS.items():
        if error_key is None:
            continue
        assert error_key in available, (
            f"{phase} 声明的错误键 {error_key} 不由 freeze 产出——校验失败时无错误可报"
        )


def test_every_handoff_product_row_carries_its_validator():
    """契约表每行都带校验器，且对空产物真能报错（真机 #2）。

    漏了那一格，agent 视图对"产物已落回但不合规"的盘面就会照"校验通过"
    陈述——与错误键缺通道是同一类断掉的反馈。
    """
    from msagent.tuner_orchestrator.phases import handoff

    for phase, (template, _, validator) in handoff.HANDOFF_PRODUCTS.items():
        assert template, f"{phase} 未声明产物路径"
        assert callable(validator), f"{phase} 未声明校验器——错误进不了 agent 视图"
        errors, _ = handoff.validate_product(phase, {}, path=template, round_no=1)
        assert errors, f"{phase} 的校验器对空产物不报错——形同虚设"


def test_handoff_detail_includes_product_and_next_step():
    """交接文案须同时给出期望产物与下一步命令。

    只说"接管"而不说交什么、交完做什么，使用者无从下手。
    """
    source = (SRC / "coordinator.py").read_text(encoding="utf-8")
    handoff = source[
        source.index("def _handoff_detail") : source.index("def _handle_idle")
    ]
    assert "期望产物" in handoff
    assert "resume" in handoff
    assert "handoff_product_rejected" in handoff, "被拒须留事件，便于事后追溯"


# ------------------------------------------- 第六维：产出的事实有没有人消费

# `freeze_predicate_inputs` 算出但**不参与任何门禁判定**的键。它们仍要落盘：
# 冻结输入整体随 `phase_decision` 事件存档，是离线重放与人工排障的依据，故"无人读"
# 本身不是缺陷——**没有声明**才是。
#
# 这一维是部署侧在核查交接契约时提出的，与第一维互为反向：第一维查"读的有没有人
# 写"，第六维查"写的有没有人读"。它当场查出 `tuning_dir_present`——由 freeze 写入、
# 全仓零读取，是 OT 回传契约从未接上留下的残迹（该阶段的门禁本应读调优结论，而当时
# 只能看到"目录存在"这一个无人消费的事实）。孤儿键本身无害，但它往往指向某个本该
# 存在的门禁被删掉或从未接上。
DIAGNOSTIC_ONLY = {
    # 阻塞说明里按需展开的字段错误清单（见 predicates._with_field_errors 与
    # coordinator._handoff_detail）
    "baseline_schema_errors",
    "round_schema_errors",
    "hotspots_schema_errors",
    "tuning_result_schema_errors",
    "redeploy_result_schema_errors",
    # 产物是否存在/是否合规的中间事实：门禁读的是据它们算出的结论，这几项留作
    # 排障时区分"产物没落回"与"落回了但不合规"
    "tuning_result_present",
    "tuning_result_schema_ok",
    "redeploy_result_present",
    "redeploy_result_schema_ok",
    # 环境与资源的现场快照：定位阻塞原因要用，不参与判定
    "resolved_port",
    "service_lease_port",
    "service_pid_namespace",
    "tools_missing",
    "torch_npu_python",
    "effective_round",
    # 五查（世界重推导，S2a）的现场快照。判定面只读 port_held_by_other
    # （decide_next_phase 预相位门→BLOCKED_ENV），其余是排障可见性：区别
    # 「没探到」与「探到被占」（cards_probe_reason）、僵死在飞名单、预算
    # 余量。产出方＝state.checks.run_world_checks 每 tick 头部落
    # state/world_checks.json，freeze 读产物落键；老 run 无该件＝键缺席
    # （C4：新门 inert，行为与装前一致）
    "world_checks_present",
    "cards_available",
    "cards_probe_reason",
    "card_count",
    "port_bindable",
    "inflight_dead",
    "budget_deadline_set",
    "budget_exhausted",
    "budget_remaining_sec",
    # 候选池与轮次的统计量：事件流里用于回看当时的候选分布与裁决
    "candidates_total",
    "candidates_blocked_or_exhausted",
    "selected_source",
    "round_action",
    "round_comparable",
    "op_speedup_pct",
    # 意图完整性的细分项：IN-2 读的是合并后的结论
    "intent_has_budget",
}


def frozen_written_keys() -> set[str]:
    """出：``freeze_predicate_inputs`` 直接赋值产出的输入键集合。"""
    source = inspect.getsource(predicates.freeze_predicate_inputs)
    return set(re.findall(r'inputs\[\s*"([a-z0-9_]+)"\s*\]\s*=', source))


def test_frozen_inputs_are_consumed_or_declared_diagnostic():
    """freeze 算出的每个事实，要么被门禁消费，要么显式声明为诊断用。

    第六维。未声明的孤儿键是"本该有个门禁读它"的信号——`tuning_dir_present` 即如此，
    它是 OPERATOR_TUNING 回传契约缺失期间唯一能看到的事实，而没有任何门禁读它。
    """
    orphans = frozen_written_keys() - gate_inputs() - DIAGNOSTIC_ONLY
    assert not orphans, (
        f"冻结输入 {sorted(orphans)} 无人消费且未声明为诊断用——"
        "若确为排障所需请加入 DIAGNOSTIC_ONLY 并写明用途；"
        "若本该有门禁读它，缺的是那个门禁"
    )


def test_diagnostic_only_keys_are_still_produced():
    """声明为诊断用的键必须真的被 freeze 产出。

    否则清单会随代码演进变成一份过期名录，反过来掩盖新出现的孤儿键。
    """
    stale = DIAGNOSTIC_ONLY - frozen_written_keys()
    assert not stale, f"DIAGNOSTIC_ONLY 中的 {sorted(stale)} 已不再由 freeze 产出"


def test_schema_error_lists_reach_the_blocked_detail():
    """算出的字段错误必须进入阻塞说明，不能只算不报。

    交接边界曾因此丢弃 27 条校验错误（AI 会话只看到"仍在等你"）；同一问题在
    BL-4 与 EV-5 上同样成立过——两处都算了 `*_schema_errors` 却只报一句
    "schema 不合法"。
    """
    source = (SRC / "phases" / "predicates.py").read_text(encoding="utf-8")
    for key in ("baseline_schema_errors", "round_schema_errors"):
        assert f'"{key}"' in source
        assert source.count(f'"{key}"') >= 2, (
            f"{key} 只被写入未被取用——字段错误算出后又丢弃，"
            "使用者只会看到一句泛泛的 schema 不合法"
        )
    assert "_with_field_errors" in source


# ------------------- 第六维（参数层）：规划器读的 run 级参数有没有产出方

# 规划器从 run 级参数读取、而命令行并不产出的键。它们分两类，必须分开声明——
# 混在一起正是 `golden_baseline_index` 能长期藏住的原因。
#
# 这一层由部署侧提出：谓词输入的孤儿查完了，`context.params.get(X)` 而全仓无人
# 设置 X 的是同一类，只是发生在参数层。查出来的后果不轻——
# `golden_baseline_index` 把着精度比对分支的门，取不到即整个分支永不被规划，
# 连带使 EV-2 恒假、E2E_VALIDATE 过不去。

# 一类：带内置缺省的调节旋钮。缺省值不改变任何裁决，只影响时长或清理策略，
# 由测试与人工补跑按需注入。
TUNING_KNOBS = {
    "health_timeout_sec",  # 服务就绪轮询上限
    "parse_timeout_sec",  # 逐 rank 解析超时
    "stop_timeout_sec",  # 停服务等待
    "ramp_up_sec",  # 压力负载爬坡余量
    "keep_raw_rounds",  # 采集原始数据保留轮数
    "tools",  # 预检要查的工具清单
    "cwd",  # 脚本执行目录
    "torch_npu_python",  # 解释器显式指定；缺省时由候选探测得出
    "projection",  # 折算报告的显式段（人工口径优先）；缺席时盘上推算兜底（结构口刀）
    "repo_dir",  # 回退用代码仓路径
    "baseline_throughput",  # 基线吞吐显式覆盖；缺省时从基线汇总读
    "candidates_remaining",  # 剩余候选数显式覆盖；缺省时取自候选池
    "e2e_mfu",  # 算子级 MFU 链开关（缺口 C）；缺省开，关＝回缺行旧观不挡其余链
    "mfu_timeout_sec",  # 算子 MFU 聚合的任务级超时
    # stop_conditions 随 op.stop_eval 派发退役（④）移出：停止判定归 agent 自判，
    # 采信开关不再由 handlers 物化进 stop_config.json——清单留着就是过期名录
}

# 二类：**判定字段**。缺省值会静默决定裁决，故必须有产出方（前序任务指标或冻结
# 输入），不得从 run 级参数兜底。这一类应当为空——有新成员就是缺了产出方。
JUDGEMENT_PARAMS: set[str] = set()


def planner_param_reads() -> set[str]:
    """出：阶段规划器从 run 级参数读取的键集合。

    匹配 ``context.params.get("x")`` 与裸 ``params.get("x")`` 两种形态——
    结构口刀后 ``projection`` 经 ``effective_projection_params(params, ...)``
    的形参读（判据面与派发面共用的单源辅助），裸形态就是它的读法。
    """
    source = (SRC / "phases" / "handlers.py").read_text(encoding="utf-8")
    return set(re.findall(r'(?:context\.)?params\.get\(\s*"([a-z0-9_]+)"', source))


def cli_produced_params() -> set[str]:
    """出：命令行与协调器实际产出的 run 级参数键集合。"""
    cli = (SRC / "cli.py").read_text(encoding="utf-8")
    coordinator = (SRC / "coordinator.py").read_text(encoding="utf-8")
    keys = set(re.findall(r'^\s*"([a-z0-9_]+)":', cli, re.M))
    keys |= set(re.findall(r'self\.params\.get\(\s*"([a-z0-9_]+)"', coordinator))
    return keys


def test_planner_params_are_produced_or_declared_as_knobs():
    """规划器读的每个 run 级参数，要么由命令行产出，要么已声明为带缺省的旋钮。

    未声明的是孤儿——它取不到时规划器会走到一条谁都没想到的分支上。
    """
    orphans = planner_param_reads() - cli_produced_params() - TUNING_KNOBS
    assert not orphans, (
        f"规划器读取的 run 级参数 {sorted(orphans)} 既无产出方也未声明为旋钮——"
        "若是判定字段，缺的是产出方（前序任务指标或冻结输入）；"
        "若确为可选旋钮，请加入 TUNING_KNOBS 并写明缺省语义"
    )


def test_judgement_fields_do_not_fall_back_to_run_params():
    """判定字段不得从 run 级参数兜底。

    `precision_pass` / `service_stable` / `comparable` 都曾如此：参数无人回写，
    于是精度恒为假（每轮判回退）、服务恒为稳（抖动的那轮照样进判定）。它们现在
    分别取自 `report.golden_compare` 指标、各轮 `bench.perf` 指标与冻结输入。
    """
    source = (SRC / "phases" / "handlers.py").read_text(encoding="utf-8")
    for field_name in ("precision_pass", "service_stable", "comparable"):
        assert f'context.params.get("{field_name}"' not in source, (
            f"{field_name} 又从 run 级参数读了——该字段决定裁决，必须有产出方"
        )
    assert not JUDGEMENT_PARAMS, (
        f"判定字段 {sorted(JUDGEMENT_PARAMS)} 仍挂在 run 级参数上，须补产出方"
    )


def test_tuning_knobs_are_still_read():
    """声明的旋钮必须真的还被读取，否则清单会变成过期名录。"""
    stale = TUNING_KNOBS - planner_param_reads()
    assert not stale, f"TUNING_KNOBS 中的 {sorted(stale)} 已不再被规划器读取"


# ---------------------------- skill 入口的两处一致性

# 必读 skill 的入口现在声明在两个地方：提示词装配（SKILL_BY_PHASE）与角色说明
# （prompts/roles/*.md）。两处是刻意的冗余——AI 从哪条路进来都能看到——但冗余
# 不加检查就是漂移源。此前还有第三处：旧 Tuner.md（双轨期兜底路径的输入）；
# 工具瘦身下线旧面时它随 Tuner.md 一并退役——老入口消失，一致性检查从三处
# 收敛到两处（TunerController.md 本身也随 SB1-5 facade 退役一并删除，人面
# 入口现为监控壳 skill /tuner）。
#
# 这一条把"记得同步"变成"不同步就红"。


def role_prompt_text(role: str) -> str:
    """出：角色说明全文。"""
    base = SRC.parents[2] / "resources" / "configs" / "default" / "prompts"
    return (base / "roles" / f"{role}.md").read_text(encoding="utf-8")


def test_skill_entries_agree_across_prompt_and_role_docs():
    """提示词装配与角色说明两处声明的 skill 入口必须一致。

    两处冗余是刻意的（AI 从哪条路进来都能看到），但冗余不加检查就是漂移源。
    """
    from msagent.tuner_orchestrator.agents.prompts import (
        ROLE_BY_PHASE,
        SKILL_BY_PHASE,
    )

    for phase, skills in SKILL_BY_PHASE.items():
        role = ROLE_BY_PHASE.get(phase)
        assert role is not None, f"{phase} 声明了 skill 却没有承接角色"
        role_md = role_prompt_text(role)
        for name in skills:
            assert name in role_md, (
                f"{phase} 的 skill {name} 不在角色说明 roles/{role}.md 里——"
                "AI 若从角色说明进来就看不到它"
            )


def test_attribution_dual_source_rule_is_stated_where_it_is_executed():
    """三来源能力映射这条硬规则，在执行它的那几处都要出现。

    漏了会把只有 cannbot 覆盖的候选误判成不可优化。三来源＝Operator 与
    Tuner 自有机制＋cannbot（analyst.md 第 3 条）；规则在 skill 与角色说明
    里都要在场。
    """
    from msagent.tuner_orchestrator.agents.prompts import SKILL_BY_PHASE
    from msagent.tuner_orchestrator.phases import model as pm

    assert "cannbot" in role_prompt_text("analyst")
    assert "hotspot-op-attribution" in SKILL_BY_PHASE[pm.G_PLAN]


def test_handoff_products_appear_in_the_role_prompts():
    """每个交接阶段的回传产物名要出现在承接它的角色说明里。

    角色说明讲"交什么形态的结论"，提示词讲"本轮交到哪个路径"；角色说明里没有产物名，
    AI 读完角色说明仍不知道自己要产出什么。
    """
    from msagent.tuner_orchestrator.agents.prompts import ROLE_BY_PHASE
    from msagent.tuner_orchestrator.phases import handoff

    for phase, role in ROLE_BY_PHASE.items():
        template = handoff.HANDOFF_PRODUCTS.get(phase, ("", None, None))[0]
        if not template:
            continue
        filename = template.rsplit("/", 1)[-1]
        assert filename in role_prompt_text(role), (
            f"{role} 的角色说明里没提 {filename}——读完它仍不知道要产出什么"
        )


# ------------------------ skill 的定位：方法权威，而非时序权威

# 被控制面接管的 skill 必须声明"流程走向不由我定"。这不是文风要求——skill 若仍以
# 时序权威的口吻写，执行者会按它排下一步，而真正排下一步的是阶段机，两者冲突时
# 没有任何机制会报错（人机边界上的断言没有校验器）。
SKILLS_UNDER_CONTROL_PLANE = {
    "tuner/hotspot-op-attribution": "归因",
    "tuner/vllm-operator-e2e-test": "基准与回灌",
    "tuner/ascend-op-rebuild": "编译安装",
    "tuner/tuner-workflow-controller": "产物契约",
    "operator/ops-performance-tuning": "算子调优",
}

# 声明"由控制面决定"的若干等价说法。要求出现其一而非指定措辞——检查的是有没有把
# 边界说清，不是文字统一。
_BOUNDARY_PHRASES = (
    "由控制面",
    "控制面的阶段机",
    "执行由控制面负责",
    "不决定流程走向",
    "不是执行顺序",
    "已被控制面接管",
    "已被控制面",
)


def skill_text(rel: str) -> str:
    """入：``rel`` 形如 ``tuner/hotspot-op-attribution`` 的 skill 相对路径。
    出：其 SKILL.md 全文。
    """
    root = SRC.parents[2] / "skills"
    return (root / rel / "SKILL.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("rel", sorted(SKILLS_UNDER_CONTROL_PLANE))
def test_skill_declares_the_control_plane_boundary(rel):
    """被接管的 skill 要明说流程走向不由自己定。

    不声明的后果是执行者按 skill 排下一步，而真正排下一步的是阶段机——两者冲突时
    没有任何机制会报错。
    """
    text = skill_text(rel)
    assert any(phrase in text for phrase in _BOUNDARY_PHRASES), (
        f"{rel} 未声明控制面边界——执行者会把它当时序权威用；"
        f"可用说法之一：{list(_BOUNDARY_PHRASES)}"
    )


def test_attribution_skill_separates_enforced_from_unenforced_rules():
    """归因 skill 要区分"已由代码强制"与"仍靠纪律守"的规则，且状态不得过时。

    一律写成"由代码判定"是另一种撒谎；反过来，已落产出方的门禁（AT-4 候选
    重复准入，10-30 ③刀接通 rejected_ops 档案）若仍写成"尚未强制"，执行者
    会自觉代行判定、与控制面重复——文本与代码现实两头都不许漂。
    """
    text = skill_text("tuner/hotspot-op-attribution")
    assert "已强制" in text and "尚未强制" in text
    assert "validate_hotspots" in text, "已强制的那条要指名代码位置，才能被核对"
    assert "readmission_ok" in text, "准入禁令那条要点名 AT-4 的输入键，才能被核对"
    assert "rejected_ops.json" in text, (
        "AT-4 已有产出方（10-30 ③刀），文案要指名拒证档案，"
        "否则状态过时同样误导"
    )


def test_tuning_skill_states_where_the_three_gates_live():
    """算子调优 skill 要说清三道门禁的判定权在代码，并标明当前已接入。

    接入前这里钉的是"尚未接入"必须明说——说成"代码会管"会让执行者提前放手。
    接入后要钉的反面：状态过时同样误导（以为没人管而自觉代行判定，或以为还要
    自觉遵守而与控制面重复）。skill 文本与代码现实对账，两头都不许漂——
    OT-2 的换次候选账（``build_failed``）接线后，门禁表不再是"将来时"。
    """
    text = skill_text("operator/ops-performance-tuning")
    assert "op_machine" in text
    assert "已接入" in text
    assert "尚未接入" not in text, "门禁已接入，状态不许留在过去"
    for gate in ("OT-2", "OT-5", "OT-6"):
        assert gate in text, f"三道门禁要点明编号，{gate} 缺失"


def test_transcriber_only_reads_fields_the_contract_declares():
    """生效态转录器读的字段，必须是交接契约告诉 AI 要写的那些。

    回放时查出：转录器读 ``data.get("port")``，而契约从未要求过这个名字（它说的是
    ``service_port``）。于是那一格在真实使用中**恒为空**——而空值不报错，只是让
    "按账本回退"少一个落点。

    这是第六维参数层（"读的有没有人写"）在交接边界上的同一形态：两个端点一个在代码
    里、一个在给 AI 看的契约文本里，而文本不会被类型检查。故此处把文本解析出来比对。
    """
    import inspect
    import re

    from msagent.tuner_orchestrator import coordinator as co
    from msagent.tuner_orchestrator.phases import handoff
    from msagent.tuner_orchestrator.phases import model as pm

    declared = {
        line.strip().split()[0]
        for line in handoff.HANDOFF_REQUIRED_FIELDS[pm.REDEPLOY]
        if line.strip() and not line.strip().startswith("三项")
    }
    declared |= set(handoff.TRANSCRIBED_FIELDS)

    source = inspect.getsource(co.Coordinator._absorb_handoff)  # noqa: SLF001
    read = set(re.findall(r'data\.get\(\s*"([a-z0-9_]+)"', source))
    unknown = read - declared
    assert not unknown, (
        f"转录器读了契约未声明的字段：{sorted(unknown)}。"
        "AI 不会写它没被要求写的字段，故这些格子在真实使用中恒为空"
    )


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
    # 未注入时审查执行器落 reject，由 OT-8 拦住——降级拦截而非降级放行
    "critic": "blocks",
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


def test_blocking_injection_points_have_a_production_producer():
    """声明为「未注入时拦住」的注入点，必须有生产代码去注入它。

    「拦住」是正确的安全默认，但它同时让一个**未完成的功能看起来像完成了**：用例里
    注入一个假件就全绿，而生产路径上那道门禁永远不通过。故两件事要一起成立。

    只认**关键字传参或属性赋值**两种注入形态。第一版写成"全仓有没有 ``critic =``"，
    结果被一个同名局部变量（``critic = _json(base / "critic.json")``）骗过去了——
    判据必须对应"注入"这个动作，不能只对应名字出现过。
    """
    blocking = [k for k, v in ABSENT_BEHAVIOUR.items() if v == "blocks"]
    assert blocking, "没有 blocks 类注入点时本用例无意义，应连同声明一起删"
    for name in blocking:
        pattern = rf"(?:[(,]\s*{name}\s*=(?!=)|\.{name}\s*=(?!=))"
        injected = [
            path.name
            for path in SRC.rglob("*.py")
            if path.name != "base.py"
            and re.search(pattern, path.read_text(encoding="utf-8"))
        ]
        assert injected, (
            f"注入点 {name} 声明为「未注入时拦住」，但生产代码里没有任何地方注入它"
            "——于是它依赖的那道门禁永远不通过，而用例因为自己注入了假件而全绿"
        )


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


def test_gate_requirements_cover_what_executors_refuse():
    """门禁的必填要求必须覆盖执行器会拒收的字段。

    **这条是真机验出来的。** agent 三条提案的 evidence 全给对了，门禁判合格、路由成
    任务、派发，**执行器才说"缺少算子名，不知道把定位结果写回哪个候选"**——两个任务
    以 `contract_violation` 失败，而 agent 侧 `denied: 0`：它收到的全部反馈都是
    "提案被接纳"。

    **更要紧的是自纠回路在这里断开**：门禁拒绝走 `policy_denial`，带 rule 与可操作的
    hint，agent 读了能改（上一轮它就是这么把缺 evidence 改对的）；执行器拒绝是**任务
    失败**，不走那条通道，agent 收不到任何可据以修正的东西。

    所以"同一件事有两套标准，而只有一方的拒绝会被反馈给提案方"这件事要机械地拦住：
    本用例按动作目录声明的必填参数构造一个最小提案，经真实门禁、真实路由、真实派发
    走一遍，断言执行器**不以契约违规失败**。门禁放行而执行器拒收即红。
    """
    from msagent.tuner_orchestrator.executors.base import ERROR_CONTRACT, ExecutorDeps
    from msagent.tuner_orchestrator.executors import register_all
    from msagent.tuner_orchestrator.intents import model as im
    from msagent.tuner_orchestrator.intents import router as ir
    from msagent.tuner_orchestrator.policy import actions as ac
    from msagent.tuner_orchestrator.policy import gate as pg
    from msagent.tuner_orchestrator.resources.leases import ResourceManager
    from msagent.tuner_orchestrator.state.artifacts import ArtifactStore
    from msagent.tuner_orchestrator.state.store import StateStore
    from msagent.tuner_orchestrator.tasks.dispatcher import Dispatcher, ExecutorRegistry

    sample: dict[str, object] = {
        "scope": "rank0 decode",
        "candidates": [{"op": "demo_op", "source": "vllm-ascend", "score_pct": 13.3}],
        "non_operator": False,
        # G 步判断记录三面（v7 S3c，attribution.analyze 必填）
        "rationale": "瓶颈在算子面，demo 候选占首",
        "expected_leverage_pct": 5.0,
        "facts": ["op_shape_topn.csv 排行"],
        # E′ 全量档蒸馏交付（v7 S3d，attribution.distill 必填）
        "top_n": [
            {
                "name": "demo_op",
                "score_pct": 13.3,
                "evidence": ["decode_128·rank0_1_ascend_pt: op_shape_topn.csv 13.3%"],
            }
        ],
        "notes": ["方法：合池 op_shape_topn.csv 与 kernel_details.csv"],
        "op": "demo_op",
        "dsl": "triton",
        "source_path": "/src/demo.py",
        "shapes_source": "kernel_details.csv 的 Input Shapes 列；dtype 由 bincount.py:110 确认",
        "shapes_topn": [["8,157", "int64"]],
        "msopprof_args": ["--kernel-name", "demo_op"],
        "benchmark_command": ["python", "bench.py"],
        # work_dir 不在共享池给静态值：提交门契约（7bcb137）要求现场已存在
        # 的目录，虚构路径会在门就被拦下——每轮循环里注入一棵真实树
        "timing_regex": r"kernel_avg_us=([0-9.]+)",
        "bound": "MTE3",
        "evidence": ["aiv_mte3_ratio"],
        "confidence": 0.8,
        "edit_round": 1,
        "diff": "--- a\n+++ b\n",
        "variable": "tile_size",
        "content": "# 报告\n",
    }

    import json
    import tempfile

    failures: list[str] = []
    for name, meta in sorted(ac.ACTION_CATALOGUE.items()):
        if not meta.proposable:
            continue
        root = Path(tempfile.mkdtemp())
        run_dir = root / "tuner-demo"
        (run_dir / "state").mkdir(parents=True)
        # 工作树（同轮真实存在）：work_dir 是机器消费面的 cwd，要求它的动作
        # 从共享池取到的须是现存目录——本检查要验「提案内容的毛病」，目录
        # 存在性是环境面，不与门契约混在同一断言里
        work_tree = root / "work" / "vllm-ascend"
        work_tree.mkdir(parents=True)
        sample["work_dir"] = str(work_tree)
        # 候选池：locate / select 要写回它
        round_dir = run_dir / "round-1"
        round_dir.mkdir(parents=True)
        (round_dir / "hotspots.json").write_text(
            json.dumps(
                {
                    "round": 1,
                    "candidates": [
                        {"op": "demo_op", "status": "pending", "source": "vllm-ascend"}
                    ],
                }
            ),
            encoding="utf-8",
        )
        store = StateStore(run_dir, "tuner-demo")
        store.create_run(model="demo")
        # 配置解析的产出：op.edit 要据它定"在哪棵树上改"。**故意指向一个非 git 目录**
        # ——此处要验的不变式只针对"提案内容的毛病"，而"工程仓没有版本控制"是环境
        # 问题（执行器以 ERROR_ENVIRONMENT 拒收，不计入本检查）。
        #
        # 若将来把它改成真 git 仓，**必须同时让工作树是脏的**：op.edit 在干净树上会
        # 以契约违规拒收（"说改了而磁盘上没改"），那一条门禁查不了，于是本检查会失败。
        (run_dir / "baseline").mkdir(parents=True, exist_ok=True)
        (run_dir / "baseline" / "resolved.json").write_text(
            json.dumps({"vllm_ascend_root": str(root / "not-a-git-repo")}),
            encoding="utf-8",
        )
        (root / "not-a-git-repo").mkdir(parents=True, exist_ok=True)
        deps = ExecutorDeps(run_dir=run_dir, http_post=lambda url, timeout: 200)
        registry = ExecutorRegistry()
        register_all(registry, deps)
        dispatcher = Dispatcher(
            run_dir,
            store,
            ResourceManager(),
            registry,
            artifacts=ArtifactStore(run_dir, store),
        )

        payload: dict[str, object] = {
            "action_name": name,
            # 参数放 args 子字典——路由就是从这里取的
            "args": {
                **{key: sample[key] for key in meta.args_required},
                # 任选其一组各补第一个
                **{group[0]: sample[group[0]] for group in meta.args_any_of},
            },
        }
        if name == "op.plan":
            # --output 门（采集件落点＝验收目录）：最小合法提案须带上它
            payload["args"]["msopprof_args"] = [
                "--kernel-name",
                "demo_op",
                "--output",
                str(run_dir / "round-1" / "tuning" / "demo_op" / "msopprof"),
            ]
        intent = im.Intent(
            intent_id=f"i-{name}",
            intent_type=im.PROPOSE_ACTION,
            phase=meta.phase_scope[0],
            round_no=1,
            payload=payload,
            evidence=list(meta.evidence_required),
        )
        decision = pg.validate_intent(intent)
        if not decision.allowed:
            failures.append(f"{name}: 门禁拒了按目录构造的最小提案（{decision.rules}）")
            store.close()
            continue
        routed = ir.route(intent, store=store, round_no=1)
        if routed.task is None:
            store.close()
            continue
        dispatcher.submit(routed.task)
        result = dispatcher.execute(routed.task)
        if not result.ok and result.error_class == ERROR_CONTRACT:
            failures.append(f"{name}: 门禁放行但执行器以契约违规拒收——{result.error}")
        store.close()

    assert not failures, "\n".join(failures)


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


def test_resolver_defaults_cann_auto_clone_true():
    """② grant 停点（10-30 晚拍板）把 cann_auto_clone 默认翻 True：默认形态
    走源码获取时序分支②直接克隆；置 false＝TOP1 撞 CANN 时停泊报人
    （BLOCKED_CANN_GRANT_MISSING）。缺省只在 config 源头实现——读点
    （predicates.freeze）不补缺省，「新默认只对装后新 run 生效」由此成立。

    上面那条键集契约只核键不核值，值翻不翻它不响——这条钉住值，防再被
    无意翻回（那会让装后新 run 一遇到 CANN 候选就全员停泊报人）。"""
    import ast

    resolver = next(
        (SRC.parent.parent.parent / "skills").rglob("resolve_e2e_config.py"), None
    )
    assert resolver is not None, "找不到解析脚本——它是 resolved.json 的产出方"
    tree = ast.parse(resolver.read_text(encoding="utf-8"))
    defaults = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(t, ast.Name) and t.id == "DEFAULT_TUNING_ARGS"
            for t in node.targets
        )
    )
    assert isinstance(defaults.value, ast.Dict)
    clone = [
        v
        for k, v in zip(defaults.value.keys, defaults.value.values)
        if isinstance(k, ast.Constant) and k.value == "cann_auto_clone"
    ]
    assert clone and isinstance(clone[0], ast.Constant) and clone[0].value is True, (
        "cann_auto_clone 缺省必须是 True——它是 ② grant 停点的预授权闸，"
        "翻回 False 会让装后新 run 一遇到 CANN 候选就停泊报人"
    )
