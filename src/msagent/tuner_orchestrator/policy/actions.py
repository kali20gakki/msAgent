"""动作目录：谁能提案、在哪个阶段可用、占什么资源、要什么证据。

这份目录是**动作元数据的单一事实源**，同时驱动三件事：

1. PolicyGate 的提案准入（动作可否被提议、是否在当前阶段可用、证据是否齐备）；
2. 装配给 AI 会话的提示词里渲染的"本阶段可提案动作"清单；
3. 阶段预算的时间定价（``typical_runtime_min``）。

**分界线按动作类型画，不按阶段画。** ``proposable=False`` 的动作是 internal-only——
只能由协调器直派，AI 提议即软拒绝。度量类动作（基准、采集、精度）全部在此列：
度量口径一旦可被提议方改动，各轮数字就不再可比，这是**度量主权**。

**目录必须与实现一致，否则它就是第二份事实源。** 三条结构性约束由契约测试保证：

* 已注册的执行器动作必须全部在目录内——不许派发未声明的动作；
* 目录声明的资源与副作用须与阶段规划器实际传入的一致；
* 目录中尚无执行器的条目**只能是 ``proposable=True``**——即"尚待 AI 承接的提案类
  动作"，而不是悄悄漏了实现的内部动作。

第三条不需要手工豁免清单：规则本身是结构性的。这是批次 7 的教训——豁免清单只要
允许写模糊理由，检查就会被理由绕过。

**「域×类」维度（v7 S1-2）**：每条动作另带 ``action_class``（exploration /
promotion / archival）与 ``domain``（v1 全量 kernel）两列。它是 §9 候裁③
「审批点按行动类分级」的目录依据——分类先落列，准入判仍走 ``proposable_in_phase``
（新维度只加列不改判，老读者零感）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from msagent.tuner_orchestrator.phases import model as pm

__all__ = [
    "ACTION_CATALOGUE",
    "ACTION_CLASS_NAMES",
    "DEFAULT_ACTION_DOMAIN",
    "DOMAIN_NAMES",
    "PROPOSABLE_ACTIONS",
    "RESOURCE_NAMES",
    "SIDE_EFFECT_NAMES",
    "ActionMetadata",
    "action",
    "actions_for_phase",
    "is_proposable_in",
    "proposable_in_phase",
]

# 资源名词表（与 resources/leases.py 的租约类别同步）。租约按名互斥，故名字写错
# 等于不互斥——必须取自封闭词表而非自由字符串。
RESOURCE_NAMES = ("service", "npu", "port", "worktree")

# 副作用类别词表。派发层据它决定是否参与幂等复用（声明了副作用的不复用），
# 迁移栅栏据它决定是否必须等任务结束。
SIDE_EFFECT_NAMES = (
    "service_lifecycle",  # 起/停服务，改变端口与显存占用
    "profiling",  # 打开采集开关，产生大量落盘
    "workspace_write",  # 写代码工作树
    "state_write",  # 写控制面的账（裁决、生效态）
    # 域代理轮的进程面（SB2）：spawn 起外部插件进程（占租借卡/端口/显存）、
    # collect 会收队收割——两向都改变机器占用面，且 collect 的幂等键不随轮询
    # 变而结论随时间变，复用＝拿首次轮询钉死后续（执行器模块 docstring 钉的
    # 派发纪律在此落成目录面）
    "domain_lease",
)

# 域词表（v7 S1-2「域×类」维度的域侧）：动作作用的目标面。v1 全量动作都在
# kernel 域；后续域（服务拓扑、通信编排等）扩这张表，不造自由字符串。
DOMAIN_NAMES = ("kernel",)

# 缺省域：动作条目不写 domain 即落 kernel（v1 的事实形态）。
DEFAULT_ACTION_DOMAIN = "kernel"

# 行动类词表（v7 S1-2）：exploration＝探查（不触碰正面资产面）、promotion＝晋级
#（把候选推进生效/转正）、archival＝归档/清理。审批点按行动类分级（§9 候裁③）
# 以它为目录依据；白名单键控仍用 proposable_in_phase——分类只加列不改判。
ACTION_CLASS_NAMES = ("exploration", "promotion", "archival")


@dataclass(frozen=True)
class ActionMetadata:
    """一个动作的元数据。

    ``proposable``：False 表示 internal-only，AI 提议即软拒绝（不进 BLOCKED）。
    ``phase_scope``：哪些阶段可用——阶段只管"此刻可用"，不管"谁能提案"，两者
    是独立的两道检查，合并会使越阶段与越权限的拒绝理由混为一谈。
    ``evidence_required``：提案时必须引用的产物字段名。**形式校验，非语义判断**——
    门禁查"引没引"，不查"引得对不对"；后者由流程闭环纠正。
    ``args_required``：提案时必须在 ``payload.args`` 里给出的动作参数名。

    **``evidence`` 与 ``args`` 回答的是两个不同的问题**，故分成两项而非合并：

    ========  ==================================================================
    evidence  你是**据什么**做出这个判断的（``kernel_details``、``source_path``）
    args      这个动作要**作用在谁身上**（``op``、``edit_round``、``diff``）
    ========  ==================================================================

    真机验出少了后者的后果：agent 三条提案的 evidence 全给对了，门禁判合格、路由成
    任务、派发，**执行器才说"缺少算子名，不知道把定位结果写回哪个候选"**。两个任务以
    ``contract_violation`` 失败，而 agent 侧 ``denied: 0``——它收到的全部反馈都是
    "提案被接纳"。

    **更要紧的是自纠回路在这里断开**：门禁拒绝走 ``policy_denial``，带 rule 与可操作
    的 hint，agent 读了能改（上一轮它就是这么把缺 evidence 改对的）；而执行器拒绝是
    **任务失败**，不走那条通道，agent 收不到任何可据以修正的东西。

    所以必填参数要在门禁这一侧声明：**同一件事不能有两套标准，而只有一方的拒绝会被
    反馈给提案方。**
    """

    name: str
    proposable: bool
    phase_scope: tuple[str, ...]
    typical_runtime_min: float
    description: str
    # 行动分类（v7 S1-2）：必填无缺省——每个动作显式落类，分类是 §9 候裁③
    # 「审批点按行动类」的目录依据。exploration＝探查 / promotion＝晋级 /
    # archival＝归档，取值在构造期对 ACTION_CLASS_NAMES 校验。
    action_class: str
    # 作用域（v7 S1-2）：v1 全量缺省 kernel，取值在构造期对 DOMAIN_NAMES 校验。
    domain: str = DEFAULT_ACTION_DOMAIN
    side_effects: tuple[str, ...] = ()
    requires_resources: tuple[str, ...] = ()
    evidence_required: tuple[str, ...] = field(default_factory=tuple)
    args_required: tuple[str, ...] = field(default_factory=tuple)
    # 「任选其一」的参数组：每组至少给一个。有些要求天然是或关系——耗时读法可以给
    # 正则也可以给 JSON 字段名，**但不能都不给**，而 args_required 只能表达"全都要"。
    # 这一项同样是被那条"门禁标准必须覆盖执行器"的契约测试逼出来的：第一版只有
    # AND 清单，于是门禁放行了一个没给读法的提案，而执行器拒收。
    args_any_of: tuple[tuple[str, ...], ...] = field(default_factory=tuple)

    def available_in(self, phase: str) -> bool:
        """入：``phase`` 阶段名。出：本动作在该阶段是否可用。"""
        return phase in self.phase_scope


def _m(
    name: str,
    *,
    proposable: bool,
    phases: tuple[str, ...],
    runtime_min: float,
    description: str,
    klass: str,
    domain: str | None = None,
    side_effects: tuple[str, ...] = (),
    resources: tuple[str, ...] = (),
    evidence: tuple[str, ...] = (),
    args: tuple[str, ...] = (),
    args_any_of: tuple[tuple[str, ...], ...] = (),
) -> ActionMetadata:
    """构造一条动作元数据并就地校验词表取值。

    入：见 :class:`ActionMetadata` 各字段。出：:class:`ActionMetadata`。
    词表在构造时就查，而不是等契约测试跑——写错资源名的后果是租约不互斥，
    那是运行期的数据竞争，越早拦住越好。``klass``/``domain`` 同纪律（S1-2）：
    行动类必填、域缺省 kernel，两者都对各自词表校验。
    """
    if klass not in ACTION_CLASS_NAMES:
        raise ValueError(
            f"{name}: 行动类 {klass!r} 不在词表 {ACTION_CLASS_NAMES} 内"
        )
    resolved_domain = DEFAULT_ACTION_DOMAIN if domain is None else domain
    if resolved_domain not in DOMAIN_NAMES:
        raise ValueError(
            f"{name}: 域 {resolved_domain!r} 不在词表 {DOMAIN_NAMES} 内"
        )
    for item in resources:
        if item not in RESOURCE_NAMES:
            raise ValueError(f"{name}: 资源名 {item!r} 不在词表 {RESOURCE_NAMES} 内")
    for item in side_effects:
        if item not in SIDE_EFFECT_NAMES:
            raise ValueError(f"{name}: 副作用 {item!r} 不在词表 {SIDE_EFFECT_NAMES} 内")
    for item in phases:
        if item not in pm.PHASES:
            raise ValueError(f"{name}: 阶段 {item!r} 不在阶段表内")
    return ActionMetadata(
        name=name,
        proposable=proposable,
        phase_scope=phases,
        typical_runtime_min=runtime_min,
        description=description,
        action_class=klass,
        domain=resolved_domain,
        side_effects=side_effects,
        requires_resources=resources,
        evidence_required=evidence,
        args_required=args,
        args_any_of=args_any_of,
    )


# ---------------------------------------------------------------- 目录

_ENTRIES: tuple[ActionMetadata, ...] = (
    # ---- PREFLIGHT：环境解析与预检，确定性 ----
    _m(
        "env.resolve",
        klass="exploration",
        proposable=False,
        phases=(pm.PREFLIGHT,),
        runtime_min=0.5,
        description="解析 e2e_config.yaml，输出 serve 命令、压测参数与自动选卡结果",
    ),
    _m(
        "env.preflight_check",
        klass="exploration",
        proposable=False,
        phases=(pm.PREFLIGHT,),
        runtime_min=1.0,
        description="核对模型路径、工具可用性、端口占用、数据集与 torch_npu 解释器",
    ),
    _m(
        "env.check_aisbench",
        klass="exploration",
        proposable=False,
        phases=(pm.PREFLIGHT,),
        runtime_min=1.0,
        description="核对 AISBench 环境链，结果并入预检报告",
    ),
    _m(
        "env.versions",
        klass="exploration",
        proposable=False,
        phases=(pm.PREFLIGHT,),
        runtime_min=0.5,
        description="落软件版本快照（torch_npu/vllm/vllm-ascend/CANN），供复盘锚定结论所在的环境",
    ),
    _m(
        "env.snapshot",
        klass="exploration",
        proposable=False,
        phases=(pm.BASELINE, pm.E2E_VALIDATE),
        runtime_min=0.1,
        description="落复测前的环境快照（温度、负载、显存、服务内存），供可比性判定",
    ),
    # ---- BASELINE / REDEPLOY / CLOSE：服务生命周期 ----
    _m(
        "service.start",
        klass="exploration",
        proposable=False,
        phases=(pm.BASELINE, pm.REDEPLOY, pm.DOMAIN_SERVING, pm.DOMAIN_QUANT, pm.DOMAIN_HYPERPARAM),
        runtime_min=8.0,
        description="后台拉起 vLLM 服务并轮询就绪；落 PID 与服务登记",
        side_effects=("service_lifecycle",),
        resources=("service", "port"),
    ),
    _m(
        "service.stop",
        klass="exploration",
        proposable=False,
        phases=(
            pm.BASELINE,
            pm.REDEPLOY,
            pm.CLOSE,
            pm.DOMAIN_SERVING,
            pm.DOMAIN_QUANT,
            pm.DOMAIN_HYPERPARAM,
        ),
        runtime_min=1.0,
        description="按自身 serve.pid 的进程组停服务（防自杀纪律代码化）",
        side_effects=("service_lifecycle",),
    ),
    # ---- 度量主权：基准与采集一律 internal-only ----
    _m(
        "bench.golden",
        klass="exploration",
        proposable=False,
        phases=(pm.BASELINE, pm.E2E_VALIDATE, pm.DOMAIN_SERVING, pm.DOMAIN_QUANT, pm.DOMAIN_HYPERPARAM),
        runtime_min=15.0,
        description="golden 精度基准（固定 seed、温度 0、并发 1，逐请求落盘）",
        resources=("service",),
    ),
    _m(
        "bench.perf",
        klass="exploration",
        proposable=False,
        phases=(pm.BASELINE, pm.E2E_VALIDATE, pm.DOMAIN_SERVING, pm.DOMAIN_QUANT, pm.DOMAIN_HYPERPARAM),
        runtime_min=12.0,
        description="perf 性能基准（stable_stage 稳态口径，多轮取中位）",
        resources=("service",),
    ),
    _m(
        "bench.aggregate",
        klass="exploration",
        proposable=False,
        phases=(pm.BASELINE, pm.E2E_VALIDATE, pm.DOMAIN_SERVING, pm.DOMAIN_QUANT, pm.DOMAIN_HYPERPARAM),
        runtime_min=0.5,
        description="把多轮 perf 结果归一化并取中位数",
    ),
    _m(
        "profile.plan",
        klass="exploration",
        proposable=False,
        phases=(pm.PROFILE,),
        runtime_min=0.5,
        description="按负载形状规划采集窗口与请求长度",
    ),
    _m(
        "profile.collect",
        klass="exploration",
        proposable=False,
        phases=(pm.PROFILE, pm.E2E_VALIDATE),
        runtime_min=10.0,
        description="压力供载 → 开采集 → 稳态窗口 → 停采集 → 归档各 rank 原始目录"
        "（archive_scope 区分 G 侧归因采集与 Q 轮复验采集）",
        side_effects=("profiling",),
        resources=("service", "npu"),
    ),
    _m(
        "profile.parse",
        klass="exploration",
        proposable=False,
        phases=(pm.PROFILE, pm.E2E_VALIDATE),
        runtime_min=25.0,
        description="逐 rank 离线解析生成 ASCEND_PROFILER_OUTPUT 交付件",
    ),
    _m(
        "profile.op_mfu",
        klass="exploration",
        proposable=False,
        phases=(pm.E2E_VALIDATE,),
        runtime_min=3.0,
        description=(
            "算子级 MFU 解析（Step 4.3）：msprof-analyze operator_mfu 逐源解析，"
            "按 selected 候选聚合中位——零样本（采集侧未开 FLOPs 打点）时成功零"
            "产物，不挡折算报告"
        ),
    ),
    _m(
        "profile.validate",
        klass="exploration",
        proposable=False,
        phases=(pm.PROFILE,),
        runtime_min=1.0,
        description="校验交付件齐备并写采集清单",
    ),
    _m(
        "profile.cleanup",
        klass="archival",
        proposable=False,
        phases=(pm.PROFILE,),
        runtime_min=1.0,
        description="清理更早轮次的采集原始数据，保留摘要指针",
    ),
    # ---- 汇总与报告 ----
    _m(
        "report.baseline_summary",
        klass="exploration",
        proposable=False,
        phases=(pm.BASELINE,),
        runtime_min=0.5,
        description="组装基线摘要并锁定度量口径",
    ),
    _m(
        "report.golden_compare",
        klass="exploration",
        proposable=False,
        phases=(pm.BASELINE, pm.E2E_VALIDATE, pm.DOMAIN_SERVING, pm.DOMAIN_QUANT, pm.DOMAIN_HYPERPARAM),
        runtime_min=2.0,
        description="逐请求比对前后预测，给出一致率与是否落入底座",
    ),
    _m(
        "report.round_summary",
        klass="exploration",
        proposable=False,
        phases=(pm.E2E_VALIDATE,),
        runtime_min=0.5,
        description="组装本轮判定输入（两个收益口径 + 本轮度量口径）",
    ),
    _m(
        "report.projection",
        klass="exploration",
        proposable=False,
        phases=(pm.E2E_VALIDATE,),
        runtime_min=2.0,
        description="生成算子收益到整网收益的四级证据折算报告",
    ),
    # ---- 裁决与回退：状态写入，不可提案 ----
    _m(
        "decide.evaluate",
        klass="promotion",
        proposable=False,
        phases=(pm.DECIDE,),
        runtime_min=0.5,
        description="执行判定脚本取 verdict 并裁决 keep/rollback/stop",
        side_effects=("state_write",),
    ),
    _m(
        "keep.execute",
        klass="promotion",
        proposable=False,
        phases=(pm.DECIDE,),
        runtime_min=0.5,
        description=(
            "keep 物化：把判定裁 keep 的树转正（git add -u 只收已跟踪、provenance "
            "全链 message），落 kept-N.json 物化标记与 kept_ops.json 正面资产账本，"
            "生效态指针改写为转正后的 HEAD"
        ),
        side_effects=("state_write", "workspace_write"),
        resources=("worktree",),
    ),
    _m(
        "rollback.execute",
        klass="archival",
        proposable=False,
        phases=(pm.ROLLBACK,),
        runtime_min=10.0,
        description="回退到上一登记生效态并复验回滚干净性",
        side_effects=("service_lifecycle", "workspace_write"),
        resources=("service", "worktree"),
    ),
    _m(
        "redeploy.execute",
        klass="promotion",
        proposable=False,
        phases=(pm.REDEPLOY,),
        runtime_min=15.0,
        description=(
            "自动回灌五类来源中的三类（python 层/triton/csrc）：清缓存或增量重编后"
            "重启服务，冒烟请求 + 产物 mtime + /proc/<pid>/maps 三层生效验证，"
            "redeploy_result.json 带 producer=executor 落盘；独立 AscendC 工程与"
            "CANN 内置只 dry-run 拼命令写日志，交人工按 ascend-op-rebuild 回灌"
        ),
        side_effects=("service_lifecycle", "workspace_write"),
        resources=("service", "worktree"),
    ),
    # ---- OPERATOR_TUNING 的确定性动作：度量主权 ----
    # 精度与性能一律 internal-only。提案能决定改什么、怎么改，决定不了自己跑一遍
    # 精度或性能——那两个数字一旦可由提议方产出，三道门禁就全是自证。
    _m(
        "op.baseline",
        klass="exploration",
        proposable=False,
        phases=(pm.OPERATOR_TUNING,),
        runtime_min=20.0,
        description="落 scope 与不可变基线（计时口径就此锁定，后续各轮沿用）",
        resources=("npu", "worktree"),
    ),
    _m(
        "op.msopprof",
        klass="exploration",
        proposable=False,
        phases=(pm.OPERATOR_TUNING,),
        runtime_min=8.0,
        description=(
            "msOpProf 采集（上板或 simulator）。采集**参数**可由 op.plan 提案，"
            "执行权在代码——自己跑一次采集会与基线不同口径"
        ),
        resources=("npu",),
    ),
    _m(
        "op.bound_analyze",
        klass="exploration",
        proposable=False,
        phases=(pm.OPERATOR_TUNING,),
        runtime_min=2.0,
        description="对 msOpProf 交付件做 Bound 初筛（给候选方向，证据由提案补）",
    ),
    _m(
        "op.caller_scan",
        klass="exploration",
        proposable=False,
        phases=(pm.OPERATOR_TUNING,),
        runtime_min=1.0,
        description=(
            "反查算子调用方（⑥d：机制②的会话内通道）——在工程树里 grep 引用该算子"
            "或指定符号的每一行，逐条给文件、行号与命中行。grep 目标是 op.plan 落盘"
            "的 work_dir 那棵树；搜索词缺省为算子名，可换更具体的符号沿包装链上溯。"
            "清单落产物不回传（经 get_artifact 读），同一搜索词同一次采集下幂等复用"
        ),
    ),
    _m(
        "op.accuracy",
        klass="exploration",
        proposable=False,
        phases=(pm.OPERATOR_TUNING,),
        runtime_min=10.0,
        description="跑本轮 patch 的工程精度全集（每轮先精度，失败则本轮回滚）",
        resources=("npu",),
    ),
    _m(
        "op.perf",
        klass="exploration",
        proposable=False,
        phases=(pm.OPERATOR_TUNING,),
        runtime_min=10.0,
        description="同口径 microbench（口径从 scope.json 读回，与基线一致）",
        resources=("npu",),
    ),
    _m(
        "op.delta_report",
        klass="exploration",
        proposable=False,
        phases=(pm.OPERATOR_TUNING,),
        runtime_min=2.0,
        description=(
            "生成 comparison.md——审查（OT-8 对账）与阶段结论门禁 OT-6 的共同输入"
        ),
    ),
    _m(
        "op.stop_eval",
        klass="exploration",
        proposable=False,
        phases=(pm.OPERATOR_TUNING,),
        runtime_min=1.0,
        # 停止判定已归 agent 自判（④，OT-7 撤后它看得见自己的 run_test 读数、
        # 目标与噪声带）；本动作不再有派发方，条目保留供历史 run 的任务回放
        # ——判据与机制不符的死分支才该删，回放能力是活机制
        description="（已退役的派发方）停止准则判定——停止判定现归 agent 自判",
    ),
    _m(
        "op.critic",
        klass="exploration",
        proposable=False,
        phases=(pm.OPERATOR_TUNING,),
        runtime_min=5.0,
        description="同步调用独立审查，落 verdict（无结论按 reject，默认不合入）",
    ),
    # ---- ATTRIBUTION 的会话内分析沙箱：分析计算放开、测量不放开 ----
    # 与 operator 的 forbidden 句「测量经 run_test 触发、禁 shell 自跑」同一条
    # 度量主权线的另一侧：沙箱只算已采数据（CPU、无卡），不起负载不采数。
    _m(
        "analysis.run",
        klass="exploration",
        proposable=False,
        phases=(pm.ATTRIBUTION,),
        runtime_min=1.0,
        description=(
            "会话内分析实验沙箱（analyst 专用）：agent 提供脚本文件集与入口，"
            "执行器落 run 目录旁的 analysis-lab/<task_id>/ 并在该目录内跑"
            "（cwd 焊死）。读侧开放整个 run 目录——已采交付件自由验算、手搓解析"
            " roofline；写侧只在沙箱。env 清空 ASCEND_RT_VISIBLE_DEVICES（无卡，"
            "torch_npu 初始化即失败——CPU 分析环境的设计形态）。脚本非零退出与"
            "超时算服务成功（退出码与输出进 metrics 供迭代）；改写已登记产物或"
            "弄脏工程树即任务失败（毕即查守护）。同输入幂等复用，改一个字即新跑"
        ),
    ),
    _m(
        "analysis.code_search",
        klass="exploration",
        proposable=False,
        phases=(pm.ATTRIBUTION,),
        runtime_min=0.5,
        description=(
            "会话内只读源码检索（analyst 专用，S1-9）：按子串在指定工程树集合里"
            "找引用，逐条给文件、行号与命中行预览；命中清单落 run 目录内 "
            "code-search/<task_id>.json（经 get_artifact 读，不整页回传）。"
            "同一搜索词＋树集幂等复用；零命中也算成功——「树里没有」本身是证据"
        ),
    ),
    # ---- 可提案动作：集中在真有多个合法下一步的两个阶段 ----
    _m(
        "attribution.distill",
        klass="exploration",
        proposable=True,
        phases=(pm.ATTRIBUTION,),
        runtime_min=4.0,
        description=(
            "E′ 全量档蒸馏（v7 S3d）：把本轮 profile 原料的结构判读蒸馏成域中立"
            "热点中性文件 hotspots_neutral.json——top_n 每条 name／score_pct／"
            "evidence（证据引用＝非空字符串列表：哪个负载·rank·哪份账本·占比"
            "多少），零命中也给空列表（那是合法结论）。notes＝方法与边界披露"
            "（读了哪些件、分母口径、哪些形态没读到）。"
            "本动作产**共享先验不产判断**：不排序选型、不赋 dsl、不下「选哪个」"
            "——排序与工具链判断归 G（attribution.analyze）。mode 与栈指纹由"
            "控制面组（档别与「站在哪个栈上」是控制面的记账，不收自报）。"
            "轻量程序档解析不出算子级摘要时脊柱会起本段会话；同 schema 双向"
            "兜底——全量档失败退轻量档产出，相位不因此阻塞"
        ),
        # profile_manifest：蒸馏站在哪次采集上是先验的成立前提（截断名单与
        # 窗口都在它里）——形式校验查引没引，不查引得对不对
        evidence=("profile_manifest",),
        # top_n/notes 是中性文件的两面：读数＋披露。notes 显式必填（schema 里
        # 它可选——机器写的轻量档永远自带方法披露，LLM 档不能比程序档更黑箱）
        args=("top_n", "notes"),
    ),
    _m(
        "attribution.analyze",
        klass="exploration",
        proposable=True,
        phases=(pm.ATTRIBUTION,),
        runtime_min=6.0,
        description=(
            "落候选池（本阶段的交付物）并留一份判断记录 attribution_plan.json"
            "（v7 S3c G 步产物、S1-6 schema：判读理由／预计杠杆／依赖事实——"
            "栈指纹由控制面组、候选由池镜像，判断面归你）。"
            "候选每项需 op / source / score_pct；status 由控制面置 pending。"
            "瓶颈非算子类时给空 candidates 并置 non_operator=true。"
            "rationale＝为什么是这些候选、瓶颈形态是什么（判断不给理由等于"
            "没判断）；expected_leverage_pct＝整份计划的预计杠杆%（无可对账"
            "预期时给 0）；facts＝计划站在哪些证据事实上（与「E′ 共享先验」"
            "对账的依据，逐条给）。"
            "源码定位与 shape 由后续 attribution.locate 补，选中由 attribution.select 标"
        ),
        evidence=("profile_manifest",),
        # **候选池是本动作的交付物**：locate/select 都是往里写回，没有建池的那一步
        # ATTRIBUTION 从干净起点走不通（真机验出）。non_operator 由 AT-2 消费，
        # 瓶颈非算子时据它路由到收尾，故必须显式给而不是默认为假。
        # rationale/expected_leverage_pct/facts（S3c）＝判断记录的三面，缺一
        # 则 attribution_plan.json 过不了 S1-6 schema——「判断不给理由等于没判断」
        # 是 schema 作者定的契约，此处只是把缺参挡在提案期（执行器仍按 schema 复验）。
        args=(
            "scope",
            "candidates",
            "non_operator",
            "rationale",
            "expected_leverage_pct",
            "facts",
        ),
    ),
    _m(
        "attribution.locate",
        klass="exploration",
        proposable=True,
        phases=(pm.ATTRIBUTION,),
        runtime_min=8.0,
        description="定位候选算子源码并交接实际调用 shape/dtype",
        evidence=("kernel_details", "source_path"),
        # 执行器的原话："缺少算子名，不知道把定位结果写回哪个候选"。
        # shapes_source 一并要求：真机上 agent 给的 dtype 是 bfloat16，而那个算子
        # 是整数计数（输入 token id、输出计数），**值看着合理而它是错的，且不报错**
        # ——同一组 shape/dtype 要喂给基线、采集与精度三处，于是三处一起错。
        args=("op", "source_path", "shapes_topn", "shapes_source"),
    ),
    _m(
        "attribution.select",
        klass="promotion",
        proposable=True,
        phases=(pm.ATTRIBUTION,),
        runtime_min=2.0,
        description=(
            "提案本轮 TOP1 候选（形式校验由代码做，一轮只允许一个）。"
            "双源候选（池里 source 是列表）须在 args 里带单值 source（vllm-ascend"
            " | vllm | cann）：选中即承诺回灌改哪个代码仓——真机 27B round-2 "
            "两发 attempt 就烧在没这条通道上"
        ),
        side_effects=("state_write",),
        evidence=("score_pct", "shapes_topn", "capability"),
        # 执行器的原话："缺少算子名，不知道选中哪个候选"。dsl 一并要求：选中即
        # 承诺用哪条工具链，而 schema 只管"选中时须单值"、不管"是否存在"——真机上
        # 选中的那条 dsl 是 None，校验过了而后面每一步都少这个事实。
        # source 不进 args_required：单源候选无需它，只有双源候选定夺时才要
        #（执行器按候选池现状拦），全局必填会把正常路径一起卡死。
        args=("op", "dsl"),
    ),
    _m(
        "op.plan",
        klass="exploration",
        proposable=True,
        phases=(pm.OPERATOR_TUNING,),
        runtime_min=5.0,
        description=(
            "提案采集用例与同型优化机制（结合能力映射命中的 skill）。"
            "msopprof_args 两种形态皆可：`msprof op` 的参数列表（探测 --help 后照抄"
            " `--flag value` 列表项，执行时原样接在 `msprof op` 后），或含 command "
            "键的字典（command 给一条完整的 shell 命令行，含 env 前缀与 &&，控制面"
            "经 bash -c 执行；其余键仅作说明，不参与执行）。"
            "msopprof_args 必须带 `--output`，且必须是验收目录的绝对路径 "
            "`<run_dir>/round-N/tuning/<op>/msopprof`——采集件由控制面在该目录验收"
            "（清单登记与下游分析都从那里读），指到别处 msprof 采集成功、验收也必"
            "空；相对路径按 msprof 的运行目录（工程仓）解析，落点必错。"
            "**采集必须产出 PipeUtilization*.csv**（下游 bound_analyzer 的契约输入，"
            "OT-3b 门禁核对）：采集通道必须是 **msprof op CLI**（参数含 "
            "`--aic-metrics=PipeUtilization`；command 委托自写脚本时把该配置写进"
            "脚本）。**torch_npu profiler 不产它**——默认五件套（ASCEND_PROFILER_"
            "OUTPUT 形态）里没有，给它加参数也不产，采集「成功」也过不了门"
            "（真机 hcom 轮实测：torch 通道迟绑定到 bound_analyze 三连败，"
            "基线+采集全白烧）。"
            "**核一眼候选记录里的 shape/dtype**：它与你在交付件或源码里实测的不符时，"
            "在本提案的 shapes_topn 里给出修正、并在 shapes_source 里给出依据"
            "（无据的修正等于换一个错）。记录值会被原样冻进基线口径，错了三处同错。"
            "另有两对条件必填：给了 accuracy_command 就要给 accuracy_covers"
            "（从测试入口到被改符号的调用链——测试存在不等于它测到你改的那段）；"
            "给了 benchmark_command 就要给耗时读法。"
            "**要改 kernel/C++（csrc、ops-* 仓、独立 AscendC）的轮次须一并给"
            " align_command**：测量前的参考对齐门按它跑两腿——腿身份"
            "（ALIGN_LEG）、输出落点（ALIGN_OUTPUT）、shape 清单（ALIGN_SHAPES）、"
            "随机 seed（ALIGN_SEED）全从环境变量读，reference 腿用 torch/torch_npu"
            " 原生等价实现算参考值、candidate 腿调被测 kernel，各 shape 的输出张量"
            "以 JSON 写到 ALIGN_OUTPUT；缺它 kernel 类轮的测量在对齐门前被拦、"
            "指路回这里补。纯 .py 改动不消费此键。"
            "**kernel/C++ 轮还要给 `effectiveness` 申报 `{artifact, check}`**："
            "artifact＝编辑生效后测量进程应加载的产物文件名（cann_builtin 例自建件 "
            "libopapi_nn.so；csrc 例编辑产出的扩展模块 .so），check 在 basename"
            "（加载账文件名全等）与 path_suffix（路径以后缀结尾）二选一——同名 "
            "vendor 件顶账（量具读旧栈）正是生效门要拦的形态，两可时选 path_suffix"
            " 钉死路径；控制面重建后以 LD_DEBUG 加载账核对，没命中＝该次测量失败"
            "（环境/构建族，拒文带期望件与加载账摘录，可复活）；必填工程形态没申报"
            "＝重建判契约错并教学。多目标工程（如 ops-nn）另给 `compile_target` "
            "指定编译目标，产物名随它走。纯 .py 改动不消费这两键。"
            "**精度命令的输出可读出精度读数时一并给 accuracy_regex**（正则，命中"
            "输出即视为测到了读数）：精度结论按「退出码 0 且输出命中」双重判据收账"
            "——退出码是外壳的不是结论的，推理服务未起时外壳照样退出码 0（假 pass"
            "落过档案）；命令打在推理服务上（如 aisbench）时这条尤其必给，纯工程"
            "测试集（pytest 自证汇总行）可不给。**正则别多包一层转义**：写成 "
            "\"accuracy\":\\\\s*\"pass\" 的反斜杠双写形态要求输出里真有字面反斜杠"
            "——JSON 精度行永远没有，会变成 exit 0 但永不命中的契约违例连死"
            "（真机 27B 三连熔断实录）；单层转义（\\s）即正确形态。缺精度命令时"
            "精度那一步不会被规划，而算子级收益判不了。**你的套件若约定了「套件自身错误」的退出码"
            "（区别于断言失败——套件自爆＝测量无效），在 accuracy_suite_error_"
            "codes 里声明它**（整数清单，如 [3]）：撞这些码的任务按测试没跑成"
            "处理，不落精度结论——不声明的话套件自爆会被记成精度未通过，照"
            "「回滚换机制」走而机制从未被测过（真机形态：套件首跑第一用例即自爆，"
            "九用例零跑成）。未在本提案声明时控制面回退读 e2e_config.yaml tuning "
            "段的同名配置，而**本提案的声明整体优先于它**——换套件即换语义，"
            "按本算子套件的源码声明，不要沿用上一套的口径。**读出来的是吞吐/带宽类读数（越大越好）时"
            "必须显式给 timing_direction=higher**——缺省按耗时（越小越好）算，"
            "方向错了整场收益判定颠倒而每一步都不报错。换了基准口径（命令、读法或"
            "方向）会让已建基线过期，控制面自动拨回重测基线。"
            "**e2e_config.yaml 没配 soc（芯片代际）时在本提案一并给出**："
            "`soc` 用代际串 a2/a3/a5（result_saver 的口径——型号串如 Ascend910B3"
            " 推不出代际，不收），`soc_basis` 给依据（现场 npu-smi 型号与 "
            "CANN/torch_npu 版本如何对应到这一代，或同场既有 run 记录的出处）。"
            "配置与提案都没有时基线任务在测量前即被拦——result_saver 的 --soc 必填"
            "且推不出来。"
            "**bound 分析判得候选已接近硬件上限时**，可在 hardware_limit_evidence "
            "里给出证据陈述（引 msopprof 读数与出处，非空字符串）——停止准则会"
            "记录它；默认仅记录不据此终止，是否采信由 run 级 stop_conditions 配置"
            "决定。**修订（盘上已有本算子的 plan.json）＝整面复用改参**：直接读"
            "盘上那份，保留它的全部字段、只改你要改的，再提。手拼字段集＝丢键"
            "（真机 r2：0034 连 align_command 都丢、0036 手拼带旧判据把判据面"
            "静默覆盖回旧版，各烧一整轮）；emit 回执的预检 warning 会点名丢掉的"
            "键，当场补齐重提"
        ),
        evidence=("shapes_topn",),
        # 采集参数、基准命令与精度命令都由本动作落盘，供确定性任务取用。
        # benchmark_command 是必填的：result_saver 只记录不测量，没有它建不了基线，
        # 而"基线建不起来"会让整段算子调优在第一个确定性任务上就停住。
        args=("op", "msopprof_args", "benchmark_command", "work_dir"),
        # 耗时读法二选一：不同工程的 harness 输出格式不同，控制面不猜，但也不能
        # 两个都不给——那样基准命令跑完了也读不出数
        args_any_of=(("timing_regex", "timing_json_field"),),
    ),
    _m(
        "op.bound_verdict",
        klass="exploration",
        proposable=True,
        phases=(pm.OPERATOR_TUNING,),
        runtime_min=5.0,
        description="给出证据化 Bound 判定（含反证与置信度）",
        evidence=("msopprof_metrics",),
        # 无证据不得先猜瓶颈：结论、证据链、置信度三者缺一不可（执行器同样拒收）
        args=("op", "bound", "evidence", "confidence"),
    ),
    _m(
        "op.edit",
        klass="promotion",
        proposable=True,
        phases=(pm.OPERATOR_TUNING,),
        runtime_min=15.0,
        # 原描述写着"文件写入限 worktree 租约内"——那个 worktree 不存在（批次 4 查明，
        # 定形为工程仓原地改 + 可靠撤销）。本描述会渲染进可提案动作清单，故必须说
        # 真话：改动落哪、谁生成 diff、怎么回退。第三棵树（cann_auto_clone 预授权的
        # 算子源仓）也要说：对 CANN 内置算子工程仓不含被改文件，agent 克隆仓上的
        # 真实编辑曾被收账面判成空 diff（真机 27B）——收账范围扩到核验后的 work_dir，
        # 但 agent 得先知道要在 work_dir 里报路径
        # op.edit 即提交（①②，10-29 拍板）：会话内改-测循环不经此门，走到这里
        # 就是判收——描述必须把「先测后提」与四检查说在前头，渲染面（可提案
        # 清单与 pending 文案）是 agent 拿到的唯一契约文本
        description=(
            "提交本轮单变量改动（先测后提）：改动落在工程仓原地（控制面从那棵树"
            " git diff 生成本轮 patch，并据它回退；写入非优化改动的文件会混进 "
            "patch 与回退范围）。提交门四检查全过才算接纳：改动须自带同指纹的"
            "精度 pass 记录与 perf 读数（会话内 run_test 先测，缺半边拒收指路"
            " run_test，fail 拒收指路回滚换机制），机制清单须收口（remaining "
            "清空或 exhausted 每条 {mechanism, evidence} 字典——证据内嵌字符串"
            "不算、机器按结构判，经 op.plan 重提）。过＝候选登记直达审查；批不"
            "批、何时批归你自判——机器只核验提交物。改动落在自己按 "
            "cann_auto_clone 预授权克隆的算子源仓时，须在 work_dir 报那棵仓的"
            "路径（在 run 目录内）——控制面核验后从那里收 diff"
        ),
        side_effects=("workspace_write",),
        resources=("worktree",),
        evidence=("bound_verdict",),
        # 改动必须落成不可变记录；单变量那一项另记，便于事后核"这一轮改了什么"
        args=("op", "edit_round", "diff", "variable"),
    ),
    # ---- 域代理轮（SB2-3）：内部直派，黑盒只钉 I/O＋状态切换 ----
    # 分工钉死：让渡/收回序列（§3.2）与四动映射是机器层（子状态机＋协调器）的
    # 编排面，执行器只提供 spawn/collect 原语——描述里说清这道分界，读目录者
    # 不至于把 lease 序列的账记到执行器头上。collect 的 klass 落 promotion：
    # 收账验账把域轮推进 CONTROL，是轮次状态的前进面（审批分级按行动类只及
    # 提案面，internal-only 条目的 klass 是信息列）。
    _m(
        "domain.spawn",
        klass="exploration",
        proposable=False,
        phases=(pm.DOMAIN_SERVING, pm.DOMAIN_QUANT, pm.DOMAIN_HYPERPARAM),
        runtime_min=1.0,
        description=(
            "发车域代理轮：三闸（崩溃恢复优先/租借卡忙拒发/预算门）→ brief 落盘"
            "（单点写盘）→ 脱管起插件进程（env 注入自停预算/收割标记/归因标记/"
            "租借设备面）→ spawn.json 记账（跨重启挂钩）。§3.2 让渡序列（停自家"
            " serve→排干验零→世界态域租借中）由机器层在派发前编排完毕"
        ),
        side_effects=("domain_lease",),
        resources=("npu", "port"),
    ),
    _m(
        "domain.collect",
        klass="promotion",
        proposable=False,
        phases=(pm.DOMAIN_SERVING, pm.DOMAIN_QUANT, pm.DOMAIN_HYPERPARAM),
        runtime_min=1.0,
        description=(
            "收账域代理轮：有界轮询（tick 有界才能响应 pause/stop）→ 终态三分"
            "（交卷验账进场/无卷退出带 stdout 尾/租约到期走 TERM→宽限→KILL 收队"
            "梯）→ REAP 按标记收割遗留。仍在跑＝still_running 交还机器层下 tick"
            " 再派；§3.2 收回序列（排干复原起服）由机器层接续编排"
        ),
        side_effects=("domain_lease",),
    ),
)

ACTION_CATALOGUE: dict[str, ActionMetadata] = {item.name: item for item in _ENTRIES}

# 可提案动作集合。**只有 6 个，且集中在 ATTRIBUTION / OPERATOR_TUNING**——
# 恰好是真有多个合法下一步的阶段。其余阶段的动作全部由协调器直派。终报不走提案：
# 收口当刻由协调器内联确定性生成（方案 A）；旧 report.final 条目 phases=(CLOSE,)
# 而无任何角色承接 CLOSE，是无人能提案的活死条目（0.5B 收口后终报从未生成），已退役。
#
# v7 S2c 成表注记：这张白名单在当前 12 相位轴上的**完整逐格映射**钉在
# ``test_proposable_whitelist_is_a_table_on_the_twelve_phase_axis``
# （tests/skills/tuner-orchestrator/test_policy_and_intents.py）。S4a（轴包装）
# 与 S4c（白名单键控迁移）动的是各条目的 phase_scope／轴词表，那张表即迁移
# 清单：改完跑它，红格即漏改格。
PROPOSABLE_ACTIONS: frozenset[str] = frozenset(
    name for name, meta in ACTION_CATALOGUE.items() if meta.proposable
)


def action(name: str) -> ActionMetadata | None:
    """入：``name`` 动作名。出：其元数据；目录中无此动作时为 None。"""
    return ACTION_CATALOGUE.get(name)


def actions_for_phase(phase: str) -> list[ActionMetadata]:
    """入：``phase`` 阶段名。出：该阶段可用的全部动作（含 internal-only），按名排序。"""
    return sorted(
        (m for m in ACTION_CATALOGUE.values() if m.available_in(phase)),
        key=lambda m: m.name,
    )


def proposable_in_phase(phase: str) -> list[ActionMetadata]:
    """入：``phase`` 阶段名。出：该阶段**可提案**的动作，按名排序。

    提示词只渲染这一份——不发给 AI 会话它必然被拒的东西。
    """
    return [m for m in actions_for_phase(phase) if m.proposable]


def is_proposable_in(name: str, phase: str) -> bool:
    """入：``name`` 动作名、``phase`` 阶段名。出：该动作此刻可否被提案。

    两个条件须同时满足：动作本身可提案，且在该阶段的 scope 内。分开判是为了让
    拒绝理由可区分——"这动作归协调器"与"这动作现在还轮不到"是两件不同的事，
    对应的 hint 也不同。
    """
    meta = ACTION_CATALOGUE.get(name)
    return meta is not None and meta.proposable and meta.available_in(phase)
