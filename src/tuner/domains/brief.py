"""handoff_brief 生成器（SB2-2：1111/1112 契约 §1——v1.2 装配面）。

**定位**：把脊柱自有的事实装配成域代理的委任状。生成器的全部纪律都是
「**单源抄送**」——口径漂移是归因四层缺陷的根，从源头杜绝：

* workload／起服面／量具实参数 ← ``baseline/resolved.json``（env.resolve 的
  冻结产物，launch 起服走的就是它——brief 与真起服同源才不会指错路）；
* 框架版本四键 ← ``baseline/env_versions.json``（d31e589 快照族；盘上键名
  ``vllm-ascend``/``CANN`` 归一成 schema 的 ``vllm_ascend``/``cann``）；
* 基线读数/噪声带 ← 调起方传入（量具实测面，不在此重算）；
* 生效面（flags/env/编辑栈）← 调起方传入或从 serve_command 解析。

**v1.2 增量**（1112 档①③④＋五裁③）：

* **launch 段**（①）：``baseline_reference.launch``＝{argv, env, recipe_ref,
  multi_node}——argv 直抄 serve_command（完整可复现起服面，不再只给指针）；
  multi_node 单机为 None，部署计划在场则抄送机制与全部服务定义。
* **多节点装配**（④）：hardware 翻 ``nodes[]``（单机＝恰一项、
  interconnect 缺席——无单源不臆造）；grant 翻 ``nodes[]``＋service_ports
  逐节点；``workload.anchor_point``＝"{host}:cards-{…}" 单机坐标。
* **shared_evidence 收口**（五裁③）：``{"prior_artifacts": [...]}``——上一轮
  subagent 输出的产物路径（首轮空数组）；脊柱自家 hotspots **不进先验段**，
  由调起方以 ``read_only_paths`` 注入白名单（先验与脊柱产物分家）。
* **prior_state＝指针**：上一轮 result.json 路径（或 null）——五裁①后插件
  自管记忆，脊柱只转写指针。

**起服完整性契约**（§1 十段语义 4）：``launch_recipe``/``recipe_ref`` 指向
resolved.json 冻结件，且该件**必须**进 ``process.read_only_paths``——指针
不进白名单＝死链，本生成器把两件事绑在同一处落（装配期保证，不靠调用方
自觉）。

**v1.3 增量**（bench_protocol 改形）：量具口径外挂 run 级
``bench_spec.json``——冻结件在场时 ``bench_protocol`` 只带
tool/tool_version/spec_file{path, sha256} 引用，spec 同步进读侧白名单，
并与 workload 的负载形状做同源对账（两处同出 e2e_config，不一致＝冻结件
过期，装配期拒绝）；冻结件缺席＝内联形（存量 run resume 按现行 resolved
面走，不回改不补冻）。

**输入侧清零**（S1-5「未验证参考不进 brief」纪律的承接面）：先验只收
调起方点名的 ``prior_artifacts``——生成器不自己去翻 run 目录猜「什么算
先验」，未验证的参考根本没有进 brief 的通道。

**确定性**：``brief_id`` 由 (slot, macro_cycle, round) 决定——同轮重生成
（崩溃恢复重发车）不换对账键，result 对账跨重试稳定。

**失败形态**：装配期 fail-closed——单源缺关键面（版本四键不全、卡号坐标
解析不出、起服 argv 不成形）直接 :class:`ValueError`，不生成半份 brief
（校验器会拒的件，生成器就不该吐出来）。

产物形态由 :func:`~tuner.domains.handoff.validate_domain_brief`
钉死；本模块只装配不落盘（写盘归 spawn 执行器——生成与交付分离，测试面
零盘面副作用）。
"""

from __future__ import annotations

import json
import socket
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tuner.domains import bench_spec
from tuner.domains import handoff as dhandoff
from tuner.phases import model as pm

__all__ = [
    "DEFAULT_MAXIMIZE_AXIS",
    "baseline_axes",
    "DomainBriefSources",
    "LeaseGrant",
    "lease_from_resolved",
    "build_domain_brief",
    "domain_round_dir",
    "serving_flags_from_command",
]

# 优化轴缺省（本脊柱 E2E 判定轴——aisbench 吞吐；显式传入可覆盖）
DEFAULT_MAXIMIZE_AXIS = "throughput_qps"

# env_versions.json 盘上键名 → brief schema 键名的归一表（单源抄送不改源、
# 只在抄送口换名——两套键名各自服务各自的消费面）。
#
# 两套键名并存：裸形（历史形态／任何旧快照）＋ env.versions 执行器实际
# 落盘的带后缀形（executors/env.py 的 ``values`` 子层：vllm_version/
# vllm_ascend_version/torch_npu_version/cann_version——与 schema 键名的
# 一处历史分叉）。两形都收，老快照与现役执行器写出的快照都过。
_VERSION_KEY_ALIASES = {
    "vllm": "vllm",
    "vllm_version": "vllm",
    "vllm-ascend": "vllm_ascend",
    "vllm_ascend": "vllm_ascend",
    "vllm_ascend_version": "vllm_ascend",
    "torch_npu": "torch_npu",
    "torch_npu_version": "torch_npu",
    "CANN": "cann",
    "cann": "cann",
    "cann_version": "cann",
}

# 租借段的三枚文字钉（契约 §1 第 7 段——全权授予/收回条款/数值位阶；
# 固定契约语言，不随 run 漂移）。ownership 是事实口径（121 刀 4b）：此前
# 承诺「卡面独占」与现场脱钩——上一域 agent 可能仍在退场（收口/让渡等活
# 是脊柱的事，agent 面无从知晓），撞忙按 gpus_busy_at_handoff 上报即诚实
# 形态；hyperparam 曾据「独占」承诺把 kernel 遗孤部署认成脊柱服务、
# needs_input 卡 24 分钟
_OWNERSHIP_TERMS = (
    "租借期内卡/端口/服务全权（起停自由；发车时刻卡面已验零——脊柱自家"
    " serve 已于发车前让渡停机，但上一域 agent 可能仍在退场，撞忙按"
    " gpus_busy_at_handoff 上报，等待或退场由脊柱裁决）"
)
_RELEASE_TERMS = "到期或交卷即收回；脊柱收回后验占用清零"
_SELF_TEST_TERMS = (
    "租借内允许自测；数值只作 internal_validation（声明），终审归脊柱 pair"
)

# 计分法文字钉（CLAUDE.md §2/§3 判定纪律——同窗同机、中位、golden 必过）
_SCORING = "same-window same-machine pair, median of 3, candidate vs baseline"

# serve_command 旗标名 → identity.model 键（dtype/quantization 单源抄送面）
_FLAG_TO_MODEL_KEYS = {
    "dtype": "dtype",
    "quantization": "quantization",
}
# serve_command 旗标名 → identity.model.parallelism 键
_FLAG_TO_PARALLELISM_KEYS = {
    "tensor-parallel-size": "tp",
    "pipeline-parallel-size": "pp",
    "expert-parallel-size": "ep",
}


@dataclass(frozen=True)
class LeaseGrant:
    """租借授权面（卡/端口/租期——每份任务书必带）。

    ``nodes`` / ``ports_by_host`` 是多机坐标；旧标量字段兼容单机调用方。
    """

    cards: tuple[int, ...]
    service_ports: tuple[int, ...]
    lease_window_s: int
    host: str = ""  # 空＝装配时取本机宿主名
    nodes: tuple[dict[str, Any], ...] = ()
    ports_by_host: dict[str, list[int]] = field(default_factory=dict)


def lease_from_resolved(resolved: dict, lease_window_s: int) -> LeaseGrant:
    """Resolve authorization coordinates once, preserving legacy scalar inputs."""
    if resolved.get("deployment") is not None:
        from domain_agents.common.model_service.plan import resources, validate_plan
        plan = validate_plan(resolved["deployment"])
        nodes, ports = resources(plan)
        if any(not node["cards"] for node in nodes):
            raise ValueError("handoff hardware/grant requires NPU cards on each host; place CPU-only router on an allocated compute host")
        return LeaseGrant(cards=tuple(nodes[0]["cards"]), service_ports=tuple(ports[nodes[0]["host"]]),
                          lease_window_s=lease_window_s, host=nodes[0]["host"],
                          nodes=tuple(nodes), ports_by_host=ports)
    return LeaseGrant(cards=_cards_from_resolved(resolved), service_ports=(int(resolved["port"]),),
                      lease_window_s=lease_window_s)


@dataclass(frozen=True)
class DomainBriefSources:
    """brief 生成的全部输入（调起方＝规划器/谓词层组装，生成器只装配）。

    必填核心＝身份与度量的单源（resolved/env_versions/npu_type/基线读数/
    噪声带）；先验面缺省空（**输入侧清零**：没点名就不进 brief）；
    ``effective_*`` 缺省从 resolved 推（flags 从 serve_command 解析、env
    直抄）——调起方有更准的生效面（如上轮 KEEP 后的配置）就显式传入。

    v1.2 形态：``prior_artifacts``＝上一槽位输出的产物路径（五裁③，
    进 shared_evidence＋read_only）；``prior_state``＝上一槽位 result.json
    路径串（指针非内容）；``prior_private_state``＝同槽位上轮
    result.private_state 指针（§2 段语义 4——盲转，只进 read_only_paths、
    不解析不校验不进任何门）。
    """

    run_dir: Path
    slot: str  # 注册清单键（serving/quant）
    macro_cycle: int
    round_no: int
    resolved: dict[str, Any]  # baseline/resolved.json
    env_versions: dict[str, Any]  # baseline/env_versions.json
    npu_type: str  # 卡型（如 Ascend910B4）——hardware.nodes[].npu 的单源
    baseline_metrics: dict[str, float]  # 轴→读数（同窗同机实测）
    noise_band_pct: float
    deadline_wall_clock_s: int
    max_turns: int
    code_id: str  # caller 审计面（observe 的码面指纹）
    # ── 可选先验面（缺省零——未点名不进 brief）──
    maximize: str = DEFAULT_MAXIMIZE_AXIS
    user_goal: tuple[str, str, float] | None = None  # (metric, op, value)
    prior_artifacts: tuple[str, ...] = ()  # 上一轮 subagent 产物路径（五裁③）
    read_only_paths: tuple[str, ...] = ()  # 调用方显式配置的源码、模型及量具路径
    effective_serving_flags: dict[str, Any] | None = None
    effective_env: dict[str, Any] | None = None
    code_edits: tuple[dict[str, Any], ...] = ()
    prior_state: str | None = None  # 上一轮 result.json 路径（指针）
    prior_private_state: str | None = None  # 同域上轮 private_state（盲转）
    # 量化底座（11-25 R2）：``state/delivered-model.json`` 的内容（链首 quant
    # 交卷后由脊柱落账）。在场＝模型身份/起服 argv/读侧白名单统一切到量化权重；
    # 缺席＝沿用 resolved 的原始模型（存量 run 与 quant 未产出的 run 同此）。
    model_base: dict[str, Any] | None = None
    host: str = ""  # 宿主名（空＝装配时取 socket.gethostname()）
    dataset_ref: str | None = None  # 负载数据集指针（有则进 workload）
    forbidden_changes: tuple[str, ...] = ("tp_degree",)
    no_regression_axes: tuple[str, ...] = ()
    # 延迟 SLO 上限表 {轴名: 毫秒}（``ttft``/``tpot``——与 LATENCY_AXES 同词）。
    # 空＝未声明＝无延迟硬约束；声明的轴同时进 no_regression_axes（相对回归
    # 与绝对上限两道门并列，装配方负责合并）
    latency_slo: dict[str, float] = field(default_factory=dict)
    # run 级时间预算账（process.time_budget）：None＝本 run 不设预算墙。
    # 键面＝{total_s, elapsed_s, remaining_disposable_s}——本轮租约另见
    # resource_grant.lease_window_s（那是这笔账切出来的一片）
    time_budget: dict[str, float] | None = None
    golden_check: bool = True
    warmup_runs: int = 1
    measure_runs: int = 3
    baseline_artifacts_dir: str | None = None
    memory_gb_per_card: float | None = None
    container_image: str | None = None
    container_name: str | None = None
    grant: LeaseGrant | None = None  # 租借凭证（恒租借型——缺席即装配 bug）
    # 槽位调用形态（槽位化边界）：first＝首入（PRELUDE 出口进槽）／
    # reloop＝宏周期重入（域链回边再进槽）。缺席＝尚未声明（域槽位随
    # 重入形态件补齐；KERNEL 槽位自入场即携带）。
    entry: str | None = None
    # 交卷件名（process.result_path 的尾段）：域槽位缺省 result.json；
    # KERNEL 槽位＝kernel_result.json（边界面出口件名）。
    result_name: str = "result.json"


def baseline_axes(
    throughput_median: Any, latency: Any = None
) -> dict[str, float]:
    """出：``baseline_reference.metrics`` 的轴→读数表（两个装配面同源）。

    入：``throughput_median`` 基线吞吐中位、``latency`` ``perf_summary`` 的
    延迟面（``{median_ttft_ms, median_tpot_ms, median_itl_ms}``；缺席＝只有
    吞吐轴）。

    轴名自带单位（``throughput_qps``／``ttft_ms``／``tpot_ms``／``itl_ms``）
    ——同一张表里混 qps 与毫秒，轴名不带单位就得靠读者记；与约束面的轴词
    （``ttft``/``tpot``，见 ``latency_slo``）差一个后缀是有意的：那边是轴
    的名字，这边是带单位的读数键。延迟轴此前整族不进 brief，agent 要判
    自己有没有踩 SLO 却看不到基线延迟是多少。
    """
    axes: dict[str, float] = {}
    if isinstance(throughput_median, (int, float)) and not isinstance(
        throughput_median, bool
    ):
        axes[DEFAULT_MAXIMIZE_AXIS] = float(throughput_median)
    if isinstance(latency, dict):
        for axis, key in (
            ("ttft_ms", "ttft_median_ms"),
            ("tpot_ms", "tpot_median_ms"),
            ("itl_ms", "itl_median_ms"),
        ):
            value = latency.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                axes[axis] = float(value)
    return axes


def domain_round_dir(run_dir: Path, slot: str, macro_cycle: int, round_no: int) -> Path:
    """出：本域轮的隔离工作区（一切写入面的根；绝对路径——插件进程视角）。

    ``round_no``＝``slot`` 这个槧位名**自己**被调起的第几次（各槧位名各自
    独立计数，不是盘面候选弧轮）——与 brief 的 ``cycle.round`` 同一个数，
    单源于 ``Coordinator._slot_invocation_count``。
    """
    return Path(run_dir) / "domains" / slot / f"c{macro_cycle}-r{round_no}"


# KERNEL 槽位名（槽位化边界——与域槽位同用本生成器，工作区各自分树）；
# 单源于 phases.model（域/KERNEL 两侧词表同一个常量）
KERNEL_SLOT = pm.KERNEL_SLOT_KEY


def kernel_round_dir(run_dir: Path, macro_cycle: int, invocation_no: int) -> Path:
    """出：KERNEL 槽位本次调用的隔离工作区（``kernel/`` 树，与 ``domains/``
    平级；轮键＝KERNEL 这个槧位名自己被调起的第几次，同一把尺、同
    ``domain_round_dir`` 的 ``round_no``——非内部候选弧）。"""
    return Path(run_dir) / KERNEL_SLOT / f"c{macro_cycle}-r{invocation_no}"



def _normalize_path_token(token: str) -> str:
    """出：路径比较用归一形（容尾斜杠/反斜杠差异，保留大小写）。"""
    return token.rstrip("/\\")


def _substitute_argv_model(
    argv: list[str], original: str, replacement: str
) -> tuple[list[str], bool]:
    """把 serve_command 里的模型 token 换成分量化权重目录。

    入：原始 argv、原模型路径、量化目录。出：``(新 argv, 是否命中)``。

    认三种形态：位置参数（``vllm serve <path>``）、``--model <path>``、
    ``--model=<path>``；路径比较容尾斜杠。``--tokenizer``/``--tokenizer=`` 的
    值不换（分词器仍在原模型目录，换了就是死链）。找不到＝调用方 fail-closed。
    """
    out: list[str] = []
    replaced = False
    skip_next = False
    wanted = _normalize_path_token(original)
    for token in argv:
        if skip_next:
            out.append(token)
            skip_next = False
            continue
        if token in ("--tokenizer", "--tokenizer-path"):
            out.append(token)
            skip_next = True
            continue
        if token.startswith(("--tokenizer=", "--tokenizer-path=")):
            out.append(token)
            continue
        if not replaced and token.startswith("--model="):
            value = token.split("=", 1)[1]
            if _normalize_path_token(value) == wanted:
                out.append(f"--model={replacement}")
                replaced = True
                continue
        # 只换**第一处**等于原模型路径的 token：后出现的同名 token 可能是
        # served-model-name 之类的其它参数值，一并改写会造出指向目录的怪值。
        if not replaced and _normalize_path_token(token) == wanted:
            out.append(replacement)
            replaced = True
            continue
        out.append(token)
    return out, replaced


def _ensure_flag(argv: list[str], flag: str, value: str) -> list[str]:
    """出：保证 argv 里 ``flag`` 的值为 ``value``（两种形态都归一成两 token 形）。

    值位若紧跟另一个旗标（``--quantization --port 8008`` 这种缺值写法），只替换
    旗标本体、保留后一个旗标，不把别的参数吞掉。
    """
    out: list[str] = []
    index = 0
    while index < len(argv):
        token = argv[index]
        if token == flag:
            out.extend([flag, value])
            has_value = index + 1 < len(argv) and not argv[index + 1].startswith("--")
            index += 2 if has_value else 1
            continue
        if token.startswith(f"{flag}="):
            out.extend([flag, value])
            index += 1
            continue
        out.append(token)
        index += 1
    if flag not in out:
        out.extend([flag, value])
    return out


def _has_flag(argv: list[str], flag: str) -> bool:
    """出：argv 里是否已声明该旗标（两 token 形或 ``=`` 形）。"""
    return any(token == flag or token.startswith(f"{flag}=") for token in argv)


def serving_flags_from_command(serve_command: Any) -> dict[str, Any]:
    """从 serve_command argv 解析 serving flags 面（``--key value``／裸开关）。

    入：``serve_command``（resolved 的完整 argv）。出：旗标字典（值做
    int/float/bool 类型还原，还原不了的留字符串）。entrypoint 与位置参数
    （``vllm serve <model>``）跳过；单横线短旗不在 vllm 面、不认。
    """
    if not isinstance(serve_command, list):
        return {}
    args = [str(a) for a in serve_command]
    flags: dict[str, Any] = {}
    i = 0
    while i < len(args) and not args[i].startswith("--"):
        i += 1  # 跳过 entrypoint 与位置参数（模型路径等）
    while i < len(args):
        token = args[i]
        if not token.startswith("--"):
            i += 1
            continue
        key = token.lstrip("-")
        if i + 1 < len(args) and not args[i + 1].startswith("--"):
            flags[key] = _coerce_flag_value(args[i + 1])
            i += 2
        else:
            flags[key] = True
            i += 1
    return flags


def _coerce_flag_value(raw: str) -> Any:
    """旗标值的 JSON 友好还原（int→float→bool→str；失败留原串）。"""
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    if raw.lower() in ("true", "false"):
        return raw.lower() == "true"
    return raw


def _cards_from_resolved(resolved: dict[str, Any]) -> tuple[int, ...]:
    """npu_devices 单源解析成卡号元组（"0,1"／[0,1] 两形态；空/坏＝装配期炸）。"""
    raw = resolved.get("npu_devices")
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.split(",") if p.strip()]
    elif isinstance(raw, (list, tuple)):
        parts = [str(p).strip() for p in raw]
    else:
        parts = []
    try:
        cards = tuple(int(p) for p in parts)
    except ValueError as exc:
        raise ValueError(
            f"npu_devices 解析不出卡号坐标（{raw!r}）——brief 的硬件面不能装糊涂"
        ) from exc
    if not cards:
        raise ValueError("npu_devices 为空——不知道在哪干，brief 不生成")
    return cards


def _argv_from_resolved(resolved: dict[str, Any]) -> list[str]:
    """serve_command 单源抄送成 launch.argv（v1.2①——完整可复现起服面）。

    非列表/空列表＝装配期炸：launch 段的存在意义就是让插件不必猜怎么起服，
    指针之外给实物；起服面不成形，brief 不生成。
    """
    serve_command = resolved.get("serve_command")
    if not isinstance(serve_command, list) or not serve_command:
        raise ValueError(
            f"resolved.serve_command 不成形（{serve_command!r}）——launch.argv "
            "单源不齐，brief 不生成"
        )
    return [str(a) for a in serve_command]


def _versions_from_snapshot(env_versions: dict[str, Any]) -> dict[str, str]:
    """env_versions.json 盘面 → 版本四键（缺一键＝装配期炸，不生成半份 brief）。

    真实落盘结构（``executors/env.py::versions()``）＝
    ``{captured_at, values: {...}, unknown: [...]}``——版本键嵌在 ``values``
    子层，不在顶层。读侧容两形：子层在场就从子层取，顶层也一并扫（兼容
    任何手工摆的扁平快照）——两源同键时子层优先（真实执行器写盘面）。
    """
    flat = dict(env_versions)
    nested = env_versions.get("values")
    if isinstance(nested, dict):
        flat = {**flat, **nested}
    normalized = {
        _VERSION_KEY_ALIASES[key]: value
        for key, value in flat.items()
        if key in _VERSION_KEY_ALIASES
    }
    missing = [k for k in ("vllm", "vllm_ascend", "torch_npu", "cann") if not normalized.get(k)]
    if missing:
        raise ValueError(
            f"env_versions 快照缺版本键：{'、'.join(missing)}"
            "——identity 的版本面单源不齐，brief 不生成（先补快照）"
        )
    return {
        key: str(normalized[key])
        for key in ("vllm", "vllm_ascend", "torch_npu", "cann")
    }


def _model_name_from_resolved(resolved: dict[str, Any]) -> str:
    name = resolved.get("served_model_name") or resolved.get("model_path")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("resolved 缺 served_model_name/model_path——模型身份不齐")
    return name.strip()


def _anchor_point(host: str, cards: tuple[int, ...]) -> str:
    """单机坐标（v1.2④）："{host}:cards-4-7"（连续段）／"{host}:cards-4,6"（离散）。"""
    if all(cards[i] + 1 == cards[i + 1] for i in range(len(cards) - 1)):
        if len(cards) == 1:
            span = str(cards[0])
        else:
            span = f"{cards[0]}-{cards[-1]}"
    else:
        span = ",".join(str(c) for c in cards)
    return f"{host}:cards-{span}"


def build_domain_brief(sources: DomainBriefSources) -> dict[str, Any]:
    """装配一份 handoff_brief（§1 十段 v1.2——纯函数，零盘面副作用）。

    入：``sources`` 单源事实。出：brief dict（保证过
    :func:`~tuner.domains.handoff.validate_domain_brief`；
    单源缺关键面时 :class:`ValueError` 装配期炸——校验器会拒的件，生成器
    就不该吐出来）。
    """
    resolved = sources.resolved
    run_dir = Path(sources.run_dir)
    slot = sources.slot
    if slot == KERNEL_SLOT:
        workspace = kernel_round_dir(
            run_dir, sources.macro_cycle, sources.round_no
        )
    else:
        if slot not in pm.DOMAIN_PHASE_NAMES:
            raise ValueError(
                f"slot {slot!r} 不在域相位词表内（{list(pm.DOMAIN_PHASE_NAMES)}）"
            )
        workspace = domain_round_dir(
            run_dir, slot, sources.macro_cycle, sources.round_no
        )

    cards = _cards_from_resolved(resolved)
    versions = _versions_from_snapshot(sources.env_versions)
    argv = _argv_from_resolved(resolved)
    original_model_path = resolved.get("model_path")
    if not isinstance(original_model_path, str) or not original_model_path.strip():
        raise ValueError("resolved 缺 model_path——模型身份不齐")
    model_path = original_model_path

    # ── 量化底座替换（11-25 R2）───────────────────────────────────────────
    # 量化在链首交出一份新权重，后续所有 role 都在它上面调优。替换面**同一处**
    # 改齐：identity.model.path、launch.argv 的模型 token、读侧白名单、量化态。
    # 只改值不扩键——brief 的键词表（_MODEL_KEYS/_LAUNCH_KEYS）零变更，role 侧
    # 不需要任何改动。
    base = sources.model_base
    tokenizer_path: str | None = None
    base_read_only: list[str] = []
    if base is not None:
        if resolved.get("deployment") is not None:
            raise ValueError(
                "量化底座暂不支持多节点部署（resolved.deployment 在场）：逐服务 "
                "argv 的模型 token 替换未实现，fail-closed 不带半截路径的 brief"
            )
        stage_model = str(base.get("model_path") or "")
        if not stage_model:
            raise ValueError("model_base 缺 model_path——底座记账件不完整")
        argv, substituted = _substitute_argv_model(argv, original_model_path, stage_model)
        if not substituted:
            raise ValueError(
                f"serve_command 里找不到模型 token（{original_model_path!r}）——"
                "量化底座无法接入起服面，fail-closed（不猜位置）"
            )
        model_path = stage_model
        base_read_only.append(stage_model)
        config = base.get("quant_config") or {}
        if isinstance(config.get("path"), str) and config["path"].strip():
            base_read_only.append(config["path"].strip())
        quantization = base.get("quantization")
        if isinstance(quantization, str) and quantization.strip():
            # 起服面同步声明量化态：role 按 argv 复起服时不能丢这个旗标，
            # 也不能留着原 argv 里的旧值（如 fp8）与 identity 打架。
            argv = _ensure_flag(argv, "--quantization", quantization.strip())
        if not base.get("tokenizer_included", False):
            # 只读 resolver 真正产出的键：``tokenizer``（缺省=model_path）。
            # ``tokenizer_path`` 是历史别名，本仓解析脚本从不产出，读它恒为
            # None 且会被 test_artifact_contracts 判为孤儿键。
            tokenizer_path = str(
                resolved.get("tokenizer") or original_model_path
            ).strip() or None
            if tokenizer_path and tokenizer_path not in base_read_only:
                base_read_only.append(tokenizer_path)
            if tokenizer_path and not _has_flag(argv, "--tokenizer") and not _has_flag(
                argv, "--tokenizer-path"
            ):
                # 量化的 saver 通常只存权重+config：分词器仍在原模型目录。
                argv = [*argv, "--tokenizer", tokenizer_path]

    host = sources.host or socket.gethostname()
    resolved_path = run_dir / "baseline" / "resolved.json"
    baseline_dir = sources.baseline_artifacts_dir or str(run_dir / "baseline")

    serving_flags = (
        sources.effective_serving_flags
        if sources.effective_serving_flags is not None
        else serving_flags_from_command(argv if base is not None else resolved.get("serve_command"))
    )
    effective_env = (
        sources.effective_env
        if sources.effective_env is not None
        else dict(resolved.get("env") or {})
    )

    perf = dict((resolved.get("aisbench_args") or {}).get("perf") or {})
    # bench_protocol 两形：spec 冻结件在场＝引用形（量具口径单源外挂，各域
    # 同引同 hash）；缺席＝内联形（spec 冻结面之前的存量 run resume——按
    # 现行 resolved 面走，不回改不补冻）
    spec_path = run_dir / bench_spec.SPEC_REL
    if spec_path.is_file():
        bench_protocol = bench_spec.spec_reference(spec_path)
    else:
        bench_protocol = {"tool": "aisbench", **perf}

    # identity.model 的可推导增面：dtype/quantization/并行度从 serve_command
    # 旗标单源抄送（解析不出的键缺席——不臆造）
    model_section: dict[str, Any] = {
        "name": _model_name_from_resolved(resolved),
        "path": model_path,
    }
    for flag_key, model_key in _FLAG_TO_MODEL_KEYS.items():
        value = serving_flags.get(flag_key)
        if isinstance(value, str) and value.strip():
            model_section[model_key] = value.strip()
    # 量化态由底座记账件定谳（先于旗标解析，避免"旗标没写就当没量化"）
    if base is not None:
        quantization = base.get("quantization")
        if isinstance(quantization, str) and quantization.strip():
            model_section["quantization"] = quantization.strip()
    parallelism = {
        model_key: serving_flags[flag_key]
        for flag_key, model_key in _FLAG_TO_PARALLELISM_KEYS.items()
        if isinstance(serving_flags.get(flag_key), int)
        and not isinstance(serving_flags.get(flag_key), bool)
    }
    if parallelism:
        model_section["parallelism"] = dict(parallelism)

    # 判式：显式目标在场用显式目标；否则「打过基线读数」——增量目标语义
    # （target_gain_pct）由调起方折算成轴判式后传入，生成器不猜。
    if sources.user_goal is not None:
        metric, op, value = sources.user_goal
        judge = {"metric": metric, "op": op, "value": value}
        user_goal: dict[str, Any] = {
            "metric": metric,
            "op": op,
            "value": value,
            "declared": True,
        }
    else:
        judge = {
            "metric": sources.maximize,
            "op": ">",
            "value": float(sources.baseline_metrics.get(sources.maximize, 0.0)),
        }
        user_goal = {"declared": False}

    # 租借凭证（恒在场——所有 agent 都是租借型）：卡面翻 nodes[]＋
    # service_ports 逐节点（单机＝恰一项）。凭证缺席＝调起方装配 bug，
    # 当场抛而不是吐一份校验器必拒的半份委任状。
    if sources.grant is None:
        raise ValueError(
            "DomainBriefSources.grant 缺席——所有 agent 均为租借型，"
            "任务书必须带卡/端口/租期；调起方须先解析出租借凭证"
        )
    grant_host = sources.grant.host or host
    grant_section: dict[str, Any] = {
        "nodes": list(sources.grant.nodes) or [{"host": grant_host, "cards": list(sources.grant.cards)}],
        "service_ports": sources.grant.ports_by_host or {grant_host: list(sources.grant.service_ports)},
        "lease_window_s": sources.grant.lease_window_s,
        "ownership": _OWNERSHIP_TERMS,
        "release_terms": _RELEASE_TERMS,
        "self_test": _SELF_TEST_TERMS,
    }

    # v1.2④：hardware 翻 nodes[]（单机＝恰一项；interconnect 无单源不臆造、
    # 缺席——多机机器面按单机全弧先行分期，开放点 10）
    hardware_node: dict[str, Any] = {
        "host": host,
        "role": "head",
        "npu": sources.npu_type,
        "cards": list(cards),
    }
    if sources.memory_gb_per_card is not None:
        hardware_node["memory_gb_per_card"] = sources.memory_gb_per_card
    container = {
        key: value
        for key, value in (
            ("image", sources.container_image),
            ("name", sources.container_name),
        )
        if value
    }
    if container:
        hardware_node["container"] = container
    hardware: dict[str, Any] = {
        "topology": "single_node",
        "nodes": [hardware_node],
    }
    deployment = None
    if resolved.get("deployment") is not None:
        from domain_agents.common.model_service.plan import hardware_nodes, validate_plan
        # Lease duration for the agent may be shorter than the baseline service
        # lifetime; resources are checked here, its runtime is capped at start.
        deployment = validate_plan(resolved["deployment"])
        hardware["nodes"] = hardware_nodes(deployment)
        hardware["topology"] = "multi_node" if len(hardware["nodes"]) > 1 else "single_node"
        if deployment.get("interconnect") is not None:
            hardware["interconnect"] = dict(deployment["interconnect"])
        declared = {n["host"]: set(n["cards"]) for n in hardware["nodes"]}
        granted = {n["host"]: set(n["cards"]) for n in grant_section["nodes"]}
        if declared != granted:
            raise ValueError("deployment resources differ from the explicit multi-node grant")
        from domain_agents.common.model_service.plan import resources
        _, ports = resources(deployment)
        expected_ports = {h: set(p) for h, p in ports.items()}
        if expected_ports != {h: set(p) for h, p in grant_section["service_ports"].items()}:
            raise ValueError("deployment ports differ from the explicit grant")
        anchor = next(n for n in hardware["nodes"] if n["cards"])
        host, cards = anchor["host"], tuple(anchor["cards"])

    workload: dict[str, Any] = {
        "isl": int(perf.get("input_len", 0)),
        "osl": int(perf.get("output_len", 0)),
        "conc": int(perf.get("batch_size", 0)),
        "anchor_point": _anchor_point(host, cards),
    }
    if sources.dataset_ref:
        workload["dataset_ref"] = sources.dataset_ref

    # workload↔spec 同源对账：两处同出 e2e_config（workload 抄 resolved 的
    # 现行键、spec 是冻结件的上游名翻译），不一致＝spec 是过期冻结件——
    # 装配期拒绝，不带一口径两说法的 brief 出去
    if spec_path.is_file():
        try:
            frozen_spec = json.loads(spec_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"bench_spec.json 不可读（{spec_path}）：{exc}"
                "——引用面须可对账，先修复或重冻 spec"
            ) from exc
        frozen_perf = frozen_spec.get("perf") if isinstance(frozen_spec, dict) else {}
        drifted = [
            f"{key}: spec={frozen_perf.get(key)!r} vs resolved={workload[short]!r}"
            for key, short in (
                ("input_tokens", "isl"),
                ("output_tokens", "osl"),
                ("concurrency", "conc"),
            )
            if not isinstance(frozen_perf, dict)
            or frozen_perf.get(key) != workload[short]
        ]
        if drifted:
            raise ValueError(
                "bench_spec.json 与当前 resolved 的负载形状不一致（"
                + "；".join(drifted)
                + "）——spec 是过期冻结件：e2e_config 变更后须重发车重冻，"
                "不得带双源漂移的量具口径进 brief"
            )

    # 读侧白名单：起服完整性契约——recipe 指针必须在场（绑死，不靠调用方
    # 自觉）；先验产物路径（agent 要读的上一槽位输出）随行；去重保序。
    read_only: list[str] = []
    for candidate in (
        str(resolved_path),
        baseline_dir,
        *base_read_only,
        *sources.prior_artifacts,
        *sources.read_only_paths,
        sources.prior_state,
    ):
        if candidate and candidate not in read_only:
            read_only.append(candidate)
    # §2 段语义 4：同域上轮 private_state 盲转——唯一脊柱动作＝原样挂入
    # 下一轮读侧白名单（不解析、不校验、不进任何门；锚定责任在调起方，
    # 装配侧只直通；缺席＝无私载、合法）。
    if sources.prior_private_state and sources.prior_private_state not in read_only:
        read_only.append(sources.prior_private_state)
    # 量具口径冻结件进读侧白名单——引用形 bench_protocol 的指针配套（指针
    # 不进白名单＝死链，与 recipe 同一条装配期纪律）
    if spec_path.is_file() and str(spec_path) not in read_only:
        read_only.append(str(spec_path))

    brief = {
        "schema_version": dhandoff.BRIEF_SCHEMA_VERSION,
        "brief_id": f"brief-{slot}-c{sources.macro_cycle}-r{sources.round_no}",
        "run_id": run_dir.name,
        "domain": slot,
        "cycle": {"macro_cycle": sources.macro_cycle, "round": sources.round_no},
        "caller": f"spine:tuner_orchestrator@{sources.code_id}",
        "identity": {
            "model": model_section,
            "framework": {
                "name": "vllm-ascend",
                "versions": versions,
            },
            "hardware": hardware,
        },
        "objective": {
            "user_goal": user_goal,
            "maximize": sources.maximize,
            "constraints": {
                "golden_pass_required": sources.golden_check,
                "no_regression_axes": list(sources.no_regression_axes),
                "forbidden_changes": list(sources.forbidden_changes),
                # 延迟 SLO 绝对上限 {轴: 毫秒}（空＝未声明）。与
                # no_regression_axes 的区别：那条是「相对基线不许涨超 5%」，
                # 这条是「绝对值不许超过这个数」——两道门并列，判卷各判各的
                "latency_slo": dict(sources.latency_slo),
            },
        },
        "workload": workload,
        "baseline_reference": {
            "effective_config": {
                "serving_flags": dict(serving_flags),
                "env": effective_env,
                "launch_recipe": str(resolved_path),
                "code_edits": [dict(e) for e in sources.code_edits],
            },
            # v1.2①：launch＝完整可复现起服面（argv 直抄 serve_command——
            # 指针之外给实物；multi_node 单机恒 None）
            "launch": {
                "argv": argv,
                "env": dict(effective_env),
                "recipe_ref": str(resolved_path),
                "multi_node": ({"mechanism": deployment["mechanism"], "workers": deployment["services"]}
                               if deployment is not None and len(deployment["services"]) > 1 else None),
            },
            "metrics": dict(sources.baseline_metrics),
            "noise_band_pct": float(sources.noise_band_pct),
            "artifacts_dir": baseline_dir,
        },
        "measurement_protocol": {
            "judge": judge,
            "scoring": _SCORING,
            "warmup_runs": sources.warmup_runs,
            "measure_runs": sources.measure_runs,
            "golden_check": sources.golden_check,
            "bench_protocol": bench_protocol,
        },
        "resource_grant": grant_section,
        # 五裁③：上一轮 subagent 输出的产物路径（首轮＝空数组）；脊柱自家
        # hotspots 走 read_only_paths 不进此段
        "shared_evidence": {
            "prior_artifacts": [str(p) for p in sources.prior_artifacts],
        },
        "process": {
            "workspace_dir": str(workspace),
            "scratch_dir": str(workspace / "scratch"),
            "evidence_dir": str(workspace / "evidence"),
            "result_path": str(workspace / sources.result_name),
            "read_only_paths": read_only,
            "deadline_wall_clock_s": sources.deadline_wall_clock_s,
            "budget": {"max_turns": sources.max_turns},
            # run 级时间账（None＝本 run 不设预算墙）：总量/已耗/可支配余量。
            # 本轮租约（resource_grant.lease_window_s）是从可支配余量里切出来
            # 的一片——agent 据此知道「这是最后一轮还是后面还有」，交卷取舍
            # 不用靠猜。扣除项（收尾窗＋终审测量价）已在可支配余量里扣掉
            "time_budget": (
                dict(sources.time_budget)
                if sources.time_budget is not None
                else None
            ),
            "prior_state": sources.prior_state,
        },
    }
    if sources.entry is not None:
        brief["entry"] = sources.entry
    if slot == "hyperparam":
        # service_ports records baseline endpoints, not a dynamic search allowlist.
        brief["resource_grant"]["port_policy"] = "all"
    from tuner.round_budget import grant
    allocation = grant(run_dir, slot)
    if allocation is not None:
        brief["schema_version"] = "1.5"
        brief["process"]["round_budget"] = allocation
    from tuner.budget import control
    budget = control(run_dir, slot)
    if budget is not None:
        brief["process"]["budget_control"] = budget
    return brief
