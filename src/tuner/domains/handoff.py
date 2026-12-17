"""handoff_brief.json 的 schema 校验（SB2-2：1111/1112 契约 §1——v1.2 词表门）。

**定位**：脊柱递给外部域代理的**委任状**按本档校验。S1-5 的五组骨架按契约
落点（「S1-5 按本 schema 往返钉死」）演进为 §1 完整形态——老五组四组原纪律
迁入新表（fail-closed 身份、单一源、不重爬起步、度量主权）。

**v1.2 增量**（1112 档，用户确认①-④）：

* **多机拓扑全面入 schema**（④）：``identity.hardware`` 翻 ``nodes[]`` 形
  （单机＝恰一项，旧 flat 键废弃）；``resource_grant`` 翻 ``nodes[]``＋
  ``service_ports`` 逐节点；``workload.anchor_point`` 多机坐标。schema 全量
  支持、**机器面按单机全弧先行分期**（开放点 10）。
* **launch 段**（①）：``baseline_reference.launch``＝{argv, env, recipe_ref,
  multi_node}——完整可复现起服面，argv 自冻结件解析（不再只给指针）。
* **shared_evidence 收口**（五裁③）：``{"prior_artifacts": [...]}`` 封闭
  键形——上一轮 subagent 输出的产物路径（首轮＝空数组）；脊柱自家
  hotspots 经 read_only_paths 交付，不再混进先验段。

**词表门（§4「顶层/嵌套未定义键一律拒」——dsl 词表门同族）**：顶层十五键
（元信息七键＋八段）封闭；嵌套**结构键**同样封闭（identity.model／objective.
constraints／process.budget……），表外加键＝契约变更、须过 schema 评审。一类
面**有意开放**并照录于此：值映射面（serving_flags/env/metrics/bench_protocol/
launch.argv/env 的键是旗标名/轴名/量具参数名/环境变量名——随配置与量具走，
schema 不偏科）。

**租借凭证**：``resource_grant`` 恒必填（所有 agent 均为租借型，自带实验
闭环、租借期内自跑）——必填键为 nodes/service_ports/ownership/release_
terms/self_test；``lease_window_s`` 仍在键表内但**可选且允许 null**（null＝
不设租约上限——角色自由执行、不按墙钟截断，是现行缺省形态）。边界照录：
``domain_agents.kernel`` 支持库另有一条 ``resource_grant=null`` 口径，表示
「CPU 夹具自测、不声明 NPU 验证」（见 ``kernel_agent/testing.py`` 的
cpu_fixture 判据）；那条口径只在该库自己的离线契约内有效，脊柱生成的任务
书永远带凭证，本校验器照脊柱口径收。

**校验形态**：错误照 :class:`~tuner.state.schema.FieldError`
返回（与 verdict/投影的 schema_errors 消费面同一种错误形态，代理可修后重交）。
"""

from __future__ import annotations

from typing import Any

from tuner.phases import model as pm
from tuner.state.schema import FieldError

__all__ = [
    "BRIEF_SCHEMA_VERSION",
    "BRIEF_TOP_LEVEL",
    "NETWORK_ENV",
    "PROTECTED_ENV",
    "DEVICE_ENV",
    "binding_warnings",
    "validate_domain_brief",
]

# 契约版本词表门：本脊柱只认这一版（更版＝契约变更，须过 schema 评审）
BRIEF_SCHEMA_VERSION = "1.4"

# These bindings describe the deployment site, not OptiX search parameters.
NETWORK_ENV = frozenset({
    "HCCL_IF_IP", "VLLM_HOST_IP", "HCCL_IF_BASE_PORT",
    "HCCL_SOCKET_IFNAME", "GLOO_SOCKET_IFNAME", "TP_SOCKET_IFNAME",
})
DEVICE_ENV = frozenset({"ASCEND_RT_VISIBLE_DEVICES", "NPU_VISIBLE_DEVICES"})
PROTECTED_ENV = NETWORK_ENV | DEVICE_ENV


def binding_warnings(baseline: dict, candidate: dict, source: str) -> list[str]:
    """Report differences without logging the values supplied by the agent."""
    warnings = []
    for keys, policy in ((DEVICE_ENV, "按分配卡号复测"), (NETWORK_ENV, "按部署网络配置复测")):
        changed, unknown = [], []
        for key in sorted(keys.intersection(candidate)):
            if baseline.get(key) is None:
                unknown.append(key)
            elif candidate[key] != baseline[key]:
                changed.append(key)
        for names, reason in ((changed, "与基线不一致"), (unknown, "缺少基线记录")):
            if names:
                warnings.append(f"{source}：{reason}，已忽略提案值，{policy}。涉及 {', '.join(names)}")
    return warnings

# 顶层可选键（槽位化边界）：entry＝槽位调用形态（first/reloop）。域槽位
# 的重入形态未落齐前缺席合法；KERNEL 槽位自入场即携带。
_BRIEF_OPTIONAL_KEYS = frozenset({"entry"})
_ENTRY_VALUES = frozenset({"first", "reloop"})

# 顶层词表（§1 全量）：元信息七键＋八段。封闭——表外键拒收。
BRIEF_TOP_LEVEL = (
    # ── 元信息：对账与路由 ──
    "schema_version",
    "brief_id",
    "run_id",
    "domain",
    "cycle",
    "caller",
    # ── 八段 ──
    "identity",
    "objective",
    "workload",
    "baseline_reference",
    "measurement_protocol",
    "resource_grant",
    "shared_evidence",
    "process",
)

# 嵌套结构键词表（§4 嵌套键一律拒——值映射面除外，见模块 docstring）
_CYCLE_KEYS = frozenset({"macro_cycle", "round"})
_MODEL_KEYS = frozenset({"name", "path", "dtype", "quantization", "parallelism"})
_PARALLELISM_KEYS = frozenset({"tp", "ep", "pp"})
_FRAMEWORK_KEYS = frozenset({"name", "versions"})
_VERSION_KEYS = frozenset({"vllm", "vllm_ascend", "torch_npu", "cann"})
_HARDWARE_KEYS = frozenset({"topology", "nodes", "interconnect"})
_NODE_KEYS = frozenset(
    {"host", "role", "npu", "cards", "memory_gb_per_card", "container"}
)
_INTERCONNECT_KEYS = frozenset({"type", "hccl"})
_CONTAINER_KEYS = frozenset({"image", "name"})
_OBJECTIVE_KEYS = frozenset({"user_goal", "maximize", "constraints"})
_USER_GOAL_KEYS = frozenset({"metric", "op", "value", "declared"})
_CONSTRAINTS_KEYS = frozenset(
    {
        "golden_pass_required",
        "no_regression_axes",
        "forbidden_changes",
        "latency_slo",
    }
)
# 延迟 SLO 轴词表（与 phases.domain_machine.LATENCY_AXES 同词——复写同值
# 纪律：改需同改）。itl 不开放为 SLO 轴：量具三键里它是派生观察量
_LATENCY_SLO_AXES = frozenset({"ttft", "tpot"})
_WORKLOAD_KEYS = frozenset({"isl", "osl", "conc", "dataset_ref", "anchor_point"})
_BASELINE_REF_KEYS = frozenset(
    {"effective_config", "metrics", "noise_band_pct", "artifacts_dir", "launch"}
)
_EFFECTIVE_KEYS = frozenset({"serving_flags", "env", "launch_recipe", "code_edits"})
_LAUNCH_KEYS = frozenset({"argv", "env", "recipe_ref", "multi_node"})
_MULTI_NODE_KEYS = frozenset({"mechanism", "workers"})
_PROTOCOL_KEYS = frozenset(
    {
        "judge",
        "scoring",
        "warmup_runs",
        "measure_runs",
        "golden_check",
        "bench_protocol",
        "note",
    }
)
_JUDGE_KEYS = frozenset({"metric", "op", "value"})
_GRANT_KEYS = frozenset(
    {
        "nodes",
        "service_ports",
        "port_policy",
        "lease_window_s",
        "ownership",
        "release_terms",
        "self_test",
    }
)
_GRANT_NODE_KEYS = frozenset({"host", "cards"})
_PROCESS_KEYS = frozenset(
    {
        "workspace_dir",
        "scratch_dir",
        "evidence_dir",
        "result_path",
        "read_only_paths",
        "deadline_wall_clock_s",
        "budget",
        "time_budget",
        "round_budget",
        "budget_control",
        "prior_state",
    }
)
_BUDGET_KEYS = frozenset({"max_turns"})
# run 级时间账三键（process.time_budget；None＝不设预算墙）
_TIME_BUDGET_KEYS = frozenset({"total_s", "elapsed_s", "remaining_disposable_s"})
_SHARED_EVIDENCE_KEYS = frozenset({"prior_artifacts"})


def validate_domain_brief(data: Any, *, path: str) -> list[FieldError]:
    """校验一份 handoff_brief（§1 十段）。

    入：``data`` 解析后的 JSON 对象、``path`` 错误定位用相对路径。
    出：字段错误列表（空＝合法）。所有顶层键必填、表外顶层/嵌套结构键拒收；
    各段按段纪律校验。顶层缺段时段内校验不级联（一个根因一条错）。
    """
    errors: list[FieldError] = []
    if not isinstance(data, dict):
        return [
            FieldError(
                path, "<root>", f"应为 JSON 对象，实际为 {type(data).__name__}"
            )
        ]

    for key in [
        k for k in data if k not in BRIEF_TOP_LEVEL and k not in _BRIEF_OPTIONAL_KEYS
    ]:
        errors.append(
            FieldError(
                path,
                key,
                "不在 brief 顶层词表内（顶层加键是契约变更，先过 schema 评审）",
            )
        )
    missing = [key for key in BRIEF_TOP_LEVEL if key not in data]
    for key in missing:
        errors.append(
            FieldError(path, key, "缺失（必填——十段各答一个不可合并的问题面）")
        )
    if missing:
        return errors  # 顶层缺段＝根因已点名，段内级联只会出噪音

    _check_meta(data, path=path, errors=errors)
    _check_identity(data["identity"], path=path, errors=errors)
    _check_objective(data["objective"], path=path, errors=errors)
    _check_workload(data["workload"], path=path, errors=errors)
    baseline = data["baseline_reference"]
    deferred = (
        data["domain"] == "kernel"
        and isinstance(baseline, dict)
        and baseline.get("metrics") == {}
        and isinstance(data["objective"], dict)
        and data["objective"].get("user_goal") == {"declared": False}
    )
    _check_baseline_reference(baseline, path=path, errors=errors, deferred=deferred)
    _check_measurement_protocol(
        data["measurement_protocol"], path=path, errors=errors, deferred=deferred
    )
    _check_resource_grant(data["resource_grant"], path=path, errors=errors)
    grant = data["resource_grant"]
    if isinstance(grant, dict) and "port_policy" in grant:
        if grant["port_policy"] not in ("listed", "all"):
            errors.append(FieldError(path, "resource_grant.port_policy", "应为 listed 或 all"))
        if grant["port_policy"] == "all" and data.get("domain") != "hyperparam":
            errors.append(FieldError(path, "resource_grant.port_policy", "all 仅允许用于 hyperparam"))
    _check_shared_evidence(data["shared_evidence"], path=path, errors=errors)
    _check_process(data["process"], path=path, errors=errors)
    if isinstance(data["process"], dict) and "round_budget" in data["process"] and data.get("schema_version") != "1.5":
        errors.append(FieldError(path, "schema_version", "round_budget requires brief schema 1.5"))
    return errors


# ---------------------------------------------------------------- 小工具


def _err(errors: list[FieldError], path: str, field: str, message: str) -> None:
    errors.append(FieldError(path, field, message))


def _is_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _reject_unknown(
    group: dict,
    vocab: frozenset[str],
    *,
    where: str,
    errors: list[FieldError],
) -> None:
    """嵌套结构键词表门（§4）：表外加键＝契约变更，逐键点名拒收。"""
    for key in [k for k in group if k not in vocab]:
        _err(
            errors,
            where,
            key,
            "不在该段结构键词表内（嵌套加键是契约变更，先过 schema 评审）",
        )


def _require(
    group: dict,
    keys: tuple[str, ...],
    *,
    where: str,
    errors: list[FieldError],
) -> None:
    for key in keys:
        if key not in group:
            _err(errors, where, key, "缺失（必填）")


def _check_str_at(
    group: dict,
    key: str,
    *,
    where: str,
    errors: list[FieldError],
    required: bool = True,
) -> None:
    if key not in group:
        if required:
            _err(errors, where, key, "缺失（必填）")
        return
    if not _is_str(group[key]):
        _err(
            errors,
            where,
            key,
            f"应为非空字符串，实际为 {type(group[key]).__name__}（值 {group[key]!r}）",
        )


def _check_int_at(
    group: dict,
    key: str,
    *,
    where: str,
    errors: list[FieldError],
    low: int,
    required: bool = True,
    allow_none: bool = False,
) -> None:
    if key not in group:
        if required:
            _err(errors, where, key, "缺失（必填）")
        return
    value = group[key]
    if value is None and allow_none:
        # 「不设上限」是显式合法值（键保留、值为 null），不是坏值
        return
    if isinstance(value, bool) or not isinstance(value, int) or value < low:
        _err(errors, where, key, f"应为 ≥{low} 的整数，实际为 {value!r}")


def _check_num_at(
    group: dict,
    key: str,
    *,
    where: str,
    errors: list[FieldError],
    low: float,
    required: bool = True,
) -> None:
    if key not in group:
        if required:
            _err(errors, where, key, "缺失（必填）")
        return
    value = group[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < low:
        _err(errors, where, key, f"应为 ≥{low} 的数值，实际为 {value!r}")


def _check_bool_at(
    group: dict, key: str, *, where: str, errors: list[FieldError]
) -> None:
    if key not in group:
        _err(errors, where, key, "缺失（必填——显式布尔，缺省不说真话）")
    elif not isinstance(group[key], bool):
        _err(errors, where, key, f"应为布尔，实际为 {group[key]!r}")


def _check_dict_at(
    group: dict,
    key: str,
    *,
    where: str,
    errors: list[FieldError],
    allow_empty: bool = False,
) -> None:
    if key not in group:
        _err(errors, where, key, "缺失（必填）")
        return
    value = group[key]
    if not isinstance(value, dict):
        _err(errors, where, key, f"类型应为对象，实际为 {type(value).__name__}")
    elif not allow_empty and not value:
        _err(errors, where, key, "为空对象（必填内容不得为空）")


def _check_list_at(
    group: dict,
    key: str,
    *,
    where: str,
    errors: list[FieldError],
    allow_empty: bool = True,
) -> None:
    if key not in group:
        _err(errors, where, key, "缺失（必填）")
        return
    value = group[key]
    if not isinstance(value, list):
        _err(errors, where, key, f"类型应为列表，实际为 {type(value).__name__}")
    elif not allow_empty and not value:
        _err(errors, where, key, "为空列表（此处要求非空）")


def _check_cards(value: Any, *, where: str, errors: list[FieldError]) -> None:
    if (
        not isinstance(value, list)
        or not value
        or any(isinstance(c, bool) or not isinstance(c, int) or c < 0 for c in value)
    ):
        _err(
            errors,
            where,
            "cards",
            "应为非空的非负整数列表（卡号坐标系——空集等于不知道在哪干）",
        )


# ---------------------------------------------------------------- 元信息


def _check_meta(data: dict, *, path: str, errors: list[FieldError]) -> None:
    """元信息六键：对账与路由面。schema_version 只认本版词表。

    ``domain``＝槧位名（注册清单键或 ``"kernel"``——域/KERNEL 共用本
    schema，分型只在 ``resource_grant``）：字符串面在此钉死为「至少是个
    可能合法的槧位名」（闭合词表，context-free）；是否**真的注册了**是
    注册/验账层才知道的事（持有注册面上下文），不在此重复判。
    """
    if data["schema_version"] not in (BRIEF_SCHEMA_VERSION, "1.5"):
        _err(
            errors,
            path,
            "schema_version",
            f"本脊柱只认 {BRIEF_SCHEMA_VERSION}（更版＝契约变更，须过 schema 评审），"
            f"实际为 {data['schema_version']!r}",
        )
    for key in ("brief_id", "run_id", "domain", "caller"):
        _check_str_at(data, key, where=path, errors=errors)
    # ``domain`` 填的是**槽位名**（注册清单键），不是相位名——词表取
    # DOMAIN_SLOT_NAMES。相位机退休的槽位（serving/framework）仍是合法键：
    # 历史 brief 与参考桩都用它；收窄到 DOMAIN_PHASE_NAMES 会把任务书词表绑死
    # 在相位表上（上游 aafcd981 退休 serving 后正是因此打红了 11 支契约测试）。
    from tuner.domains import DOMAIN_SLOT_NAMES

    valid_domains = tuple(dict.fromkeys((*DOMAIN_SLOT_NAMES, pm.KERNEL_SLOT_KEY)))
    if _is_str(data.get("domain")) and data["domain"] not in valid_domains:
        _err(
            errors,
            path,
            "domain",
            f"不在槧位词表内（域注册键或 \"kernel\"：{list(valid_domains)}）",
        )
    if "entry" in data and data["entry"] not in _ENTRY_VALUES:
        _err(
            errors,
            path,
            "entry",
            f"槽位调用形态词表为 first|reloop，实际为 {data['entry']!r}",
        )
    cycle = data["cycle"]
    if not isinstance(cycle, dict):
        _err(errors, path, "cycle", f"类型应为对象（宏周期号＋轮号），实际为 {type(cycle).__name__}")
        return
    _reject_unknown(cycle, _CYCLE_KEYS, where="cycle", errors=errors)
    _require(cycle, ("macro_cycle", "round"), where="cycle", errors=errors)
    _check_int_at(cycle, "macro_cycle", where="cycle", errors=errors, low=0)
    _check_int_at(cycle, "round", where="cycle", errors=errors, low=1)


# ---------------------------------------------------------------- identity


def _check_identity(group: Any, *, path: str, errors: list[FieldError]) -> None:
    """identity：模型/框架/硬件三元组——身份不符 fail-closed（echo 四键之源）。

    版本四键单源抄送 env_versions.json（vllm/vllm_ascend/torch_npu/cann），
    brief 不另立口径——口径漂移是归因四层缺陷的根，从源头杜绝。
    """
    if not isinstance(group, dict):
        _err(errors, path, "identity", f"类型应为对象，实际为 {type(group).__name__}")
        return

    model = group.get("model")
    if not isinstance(model, dict):
        _err(errors, path, "identity.model", "类型应为对象（模型身份）")
    else:
        _reject_unknown(model, _MODEL_KEYS, where="identity.model", errors=errors)
        _check_str_at(model, "name", where="identity.model", errors=errors)
        _check_str_at(model, "path", where="identity.model", errors=errors)
        _check_str_at(
            model, "dtype", where="identity.model", errors=errors, required=False
        )
        quantization = model.get("quantization")
        if quantization is not None and not _is_str(quantization):
            _err(
                errors,
                "identity.model",
                "quantization",
                f"应为 null 或非空字符串（量化态），实际为 {quantization!r}",
            )
        parallelism = model.get("parallelism")
        if parallelism is not None:
            if not isinstance(parallelism, dict):
                _err(
                    errors,
                    "identity.model",
                    "parallelism",
                    f"类型应为对象（并行度），实际为 {type(parallelism).__name__}",
                )
            else:
                _reject_unknown(
                    parallelism,
                    _PARALLELISM_KEYS,
                    where="identity.model.parallelism",
                    errors=errors,
                )
                for key in ("tp", "ep", "pp"):
                    _check_int_at(
                        parallelism,
                        key,
                        where="identity.model.parallelism",
                        errors=errors,
                        low=0,
                        required=False,
                    )

    framework = group.get("framework")
    if not isinstance(framework, dict):
        _err(errors, path, "identity.framework", "类型应为对象（框架身份）")
    else:
        _reject_unknown(
            framework, _FRAMEWORK_KEYS, where="identity.framework", errors=errors
        )
        _check_str_at(framework, "name", where="identity.framework", errors=errors)
        versions = framework.get("versions")
        if not isinstance(versions, dict):
            _err(
                errors,
                "identity.framework",
                "versions",
                f"类型应为对象（版本四键——单源抄送 env_versions.json），"
                f"实际为 {type(versions).__name__}",
            )
        else:
            _reject_unknown(
                versions,
                _VERSION_KEYS,
                where="identity.framework.versions",
                errors=errors,
            )
            _require(
                versions,
                ("vllm", "vllm_ascend", "torch_npu", "cann"),
                where="identity.framework.versions",
                errors=errors,
            )
            for key in ("vllm", "vllm_ascend", "torch_npu", "cann"):
                _check_str_at(
                    versions, key, where="identity.framework.versions", errors=errors
                )

    hardware = group.get("hardware")
    if not isinstance(hardware, dict):
        _err(errors, path, "identity.hardware", "类型应为对象（硬件面）")
    else:
        _reject_unknown(
            hardware, _HARDWARE_KEYS, where="identity.hardware", errors=errors
        )
        # v1.2④：topology（single_node/cluster）＋nodes[] 逐节点（单机＝恰一项，
        # 旧 flat 键 npu/cards 废弃——schema 支持多机、机器面按单机先行分期）
        _check_str_at(
            hardware, "topology", where="identity.hardware", errors=errors
        )
        nodes = hardware.get("nodes")
        if (
            not isinstance(nodes, list)
            or not nodes
            or any(not isinstance(n, dict) for n in nodes)
        ):
            _err(
                errors,
                "identity.hardware",
                "nodes",
                "应为非空的对象列表（v1.2④——单机＝恰一项，多机＝逐节点）",
            )
        else:
            for index, node in enumerate(nodes):
                _check_hardware_node(
                    node, where=f"identity.hardware.nodes[{index}]", errors=errors
                )
        interconnect = hardware.get("interconnect")
        if interconnect is not None:
            if not isinstance(interconnect, dict):
                _err(
                    errors,
                    "identity.hardware",
                    "interconnect",
                    f"类型应为对象（互联面——单机可缺席），实际为 "
                    f"{type(interconnect).__name__}",
                )
            else:
                _reject_unknown(
                    interconnect,
                    _INTERCONNECT_KEYS,
                    where="identity.hardware.interconnect",
                    errors=errors,
                )
                _check_str_at(
                    interconnect,
                    "type",
                    where="identity.hardware.interconnect",
                    errors=errors,
                )
                hccl = interconnect.get("hccl")
                if hccl is not None and not _is_str(hccl):
                    _err(
                        errors,
                        "identity.hardware.interconnect",
                        "hccl",
                        f"应为 null 或非空字符串（HCCL 版本），实际为 {hccl!r}",
                    )


def _check_hardware_node(node: dict, *, where: str, errors: list[FieldError]) -> None:
    """hardware.nodes[] 单节点：host/role/npu/cards（v1.2④——多机坐标的节点面）。

    npu/cards 从 hardware 层下放到节点层（单机＝恰一项节点携带全部）；容器面
    同步下放。旧 flat 形态（hardware.npu/hardware.cards）已废弃。
    """
    _reject_unknown(node, _NODE_KEYS, where=where, errors=errors)
    _check_str_at(node, "host", where=where, errors=errors)
    _check_str_at(node, "role", where=where, errors=errors)
    _check_str_at(node, "npu", where=where, errors=errors)
    _check_cards(node.get("cards"), where=where, errors=errors)
    _check_num_at(
        node,
        "memory_gb_per_card",
        where=where,
        errors=errors,
        low=0,
        required=False,
    )
    container = node.get("container")
    if container is not None:
        if not isinstance(container, dict):
            _err(
                errors,
                where,
                "container",
                f"类型应为对象（容器面），实际为 {type(container).__name__}",
            )
        else:
            _reject_unknown(
                container, _CONTAINER_KEYS, where=f"{where}.container", errors=errors
            )
            for key in ("image", "name"):
                _check_str_at(
                    container,
                    key,
                    where=f"{where}.container",
                    errors=errors,
                    required=False,
                )


# ---------------------------------------------------------------- objective


def _check_objective(group: Any, *, path: str, errors: list[FieldError]) -> None:
    """objective：怎么算赢——user_goal 未声明走 maximize（S2e 快速通道同构）。"""
    if not isinstance(group, dict):
        _err(errors, path, "objective", f"类型应为对象，实际为 {type(group).__name__}")
        return
    _reject_unknown(group, _OBJECTIVE_KEYS, where="objective", errors=errors)

    user_goal = group.get("user_goal")
    if not isinstance(user_goal, dict):
        _err(
            errors,
            "objective",
            "user_goal",
            f"类型应为对象（未声明＝declared:false 在场，不是整段缺席），"
            f"实际为 {type(user_goal).__name__}",
        )
    else:
        _reject_unknown(
            user_goal, _USER_GOAL_KEYS, where="objective.user_goal", errors=errors
        )
        _check_bool_at(
            user_goal, "declared", where="objective.user_goal", errors=errors
        )
        if user_goal.get("declared") is True:
            # 已声明：判式三键全必填
            _require(
                user_goal,
                ("metric", "op", "value"),
                where="objective.user_goal",
                errors=errors,
            )
            _check_str_at(
                user_goal, "metric", where="objective.user_goal", errors=errors
            )
            _check_str_at(user_goal, "op", where="objective.user_goal", errors=errors)
            _check_num_at(
                user_goal,
                "value",
                where="objective.user_goal",
                errors=errors,
                low=0,
            )

    _check_str_at(group, "maximize", where="objective", errors=errors)

    constraints = group.get("constraints")
    if not isinstance(constraints, dict):
        _err(errors, "objective", "constraints", "类型应为对象（硬约束组）")
    else:
        _reject_unknown(
            constraints, _CONSTRAINTS_KEYS, where="objective.constraints", errors=errors
        )
        _check_bool_at(
            constraints,
            "golden_pass_required",
            where="objective.constraints",
            errors=errors,
        )
        for key in ("no_regression_axes", "forbidden_changes"):
            _check_list_at(
                constraints, key, where="objective.constraints", errors=errors
            )
        _check_latency_slo(constraints.get("latency_slo"), errors=errors)


def _check_latency_slo(slo: Any, *, errors: list[FieldError]) -> None:
    """latency_slo：延迟绝对上限表 ``{轴: 毫秒}``——常驻键，空字典＝未声明。

    轴名封闭（``ttft``/``tpot``——未知轴会让「设了约束」在判卷侧静默落空，
    与 v1 的「未知轴记档不拦人」口径分家：那条管的是相对回归轴的历史面，
    这里是新键，一上来就封死）；值须正数（0/负数＝无意义上限）。
    """
    where = "objective.constraints"
    if slo is None:
        _err(errors, where, "latency_slo", "缺失（必填；未声明写空对象 {}）")
        return
    if not isinstance(slo, dict):
        _err(
            errors,
            where,
            "latency_slo",
            f"类型应为对象（轴→毫秒上限），实际为 {type(slo).__name__}",
        )
        return
    for axis, limit in slo.items():
        if axis not in _LATENCY_SLO_AXES:
            _err(
                errors,
                where,
                f"latency_slo.{axis}",
                f"轴名不在词表内（可选：{sorted(_LATENCY_SLO_AXES)}）",
            )
            continue
        if isinstance(limit, bool) or not isinstance(limit, (int, float)):
            _err(
                errors,
                where,
                f"latency_slo.{axis}",
                f"类型应为数值（毫秒），实际为 {type(limit).__name__}",
            )
        elif float(limit) <= 0:
            _err(
                errors, where, f"latency_slo.{axis}", f"应为正数，实际为 {limit}"
            )


# ---------------------------------------------------------------- workload


def _check_workload(group: Any, *, path: str, errors: list[FieldError]) -> None:
    """workload：单一源——抄 resolved.json 的负载口径三件套，不另立。"""
    if not isinstance(group, dict):
        _err(errors, path, "workload", f"类型应为对象，实际为 {type(group).__name__}")
        return
    _reject_unknown(group, _WORKLOAD_KEYS, where="workload", errors=errors)
    for key in ("isl", "osl", "conc"):
        _check_int_at(group, key, where="workload", errors=errors, low=0)
    for key in ("dataset_ref", "anchor_point"):
        _check_str_at(group, key, where="workload", errors=errors, required=False)


# -------------------------------------------------------- baseline_reference


def _check_baseline_reference(
    group: Any, *, path: str, errors: list[FieldError], deferred: bool
) -> None:
    """baseline_reference：从调起者最优起步——完整生效面＋读数＋噪声带＋产物目录。

    ``effective_config`` 四面全必填：起步面残缺＝把调起者做过的搜索扔给域重爬。
    ``launch_recipe`` 是指针（冻结件路径）——起服完整性契约（须自含完整起服面、
    且进 read_only_paths 否则指针＝死链）在生成器纪律里落，schema 层只钉指针在场。
    """
    if not isinstance(group, dict):
        _err(
            errors,
            path,
            "baseline_reference",
            f"类型应为对象，实际为 {type(group).__name__}",
        )
        return
    _reject_unknown(
        group, _BASELINE_REF_KEYS, where="baseline_reference", errors=errors
    )

    effective = group.get("effective_config")
    if not isinstance(effective, dict):
        _err(
            errors,
            "baseline_reference",
            "effective_config",
            "类型应为对象（完整生效面）",
        )
    else:
        _reject_unknown(
            effective,
            _EFFECTIVE_KEYS,
            where="baseline_reference.effective_config",
            errors=errors,
        )
        _require(
            effective,
            ("serving_flags", "env", "launch_recipe", "code_edits"),
            where="baseline_reference.effective_config",
            errors=errors,
        )
        _check_dict_at(
            effective,
            "serving_flags",
            where="baseline_reference.effective_config",
            errors=errors,
            allow_empty=True,
        )
        _check_dict_at(
            effective,
            "env",
            where="baseline_reference.effective_config",
            errors=errors,
            allow_empty=True,
        )
        _check_str_at(
            effective,
            "launch_recipe",
            where="baseline_reference.effective_config",
            errors=errors,
        )
        _check_list_at(
            effective,
            "code_edits",
            where="baseline_reference.effective_config",
            errors=errors,
        )

    _check_dict_at(group, "metrics", where="baseline_reference", errors=errors, allow_empty=deferred)
    _check_num_at(
        group, "noise_band_pct", where="baseline_reference", errors=errors, low=0
    )
    _check_str_at(group, "artifacts_dir", where="baseline_reference", errors=errors)
    # v1.2①：launch＝完整可复现起服面（argv 自冻结件解析——指针之外给实物，
    # 插件不需要自己去猜怎么起服）
    launch = group.get("launch")
    if not isinstance(launch, dict):
        _err(
            errors,
            "baseline_reference",
            "launch",
            "类型应为对象（v1.2①——完整可复现起服面）",
        )
    else:
        _reject_unknown(
            launch, _LAUNCH_KEYS, where="baseline_reference.launch", errors=errors
        )
        _check_list_at(
            launch,
            "argv",
            where="baseline_reference.launch",
            errors=errors,
            allow_empty=False,
        )
        if isinstance(launch.get("argv"), list) and any(
            not isinstance(a, str) for a in launch["argv"]
        ):
            _err(
                errors,
                "baseline_reference.launch",
                "argv",
                "应为字符串列表（起服命令行——冻结件解析产物）",
            )
        _check_dict_at(
            launch,
            "env",
            where="baseline_reference.launch",
            errors=errors,
            allow_empty=True,
        )
        _check_str_at(
            launch,
            "recipe_ref",
            where="baseline_reference.launch",
            errors=errors,
        )
        multi_node = launch.get("multi_node")
        if multi_node is not None:
            if not isinstance(multi_node, dict):
                _err(
                    errors,
                    "baseline_reference.launch",
                    "multi_node",
                    f"应为 null（单机）或对象（多机起服面），实际为 "
                    f"{type(multi_node).__name__}",
                )
            else:
                _reject_unknown(
                    multi_node,
                    _MULTI_NODE_KEYS,
                    where="baseline_reference.launch.multi_node",
                    errors=errors,
                )
                _check_str_at(
                    multi_node,
                    "mechanism",
                    where="baseline_reference.launch.multi_node",
                    errors=errors,
                )
                _check_list_at(
                    multi_node,
                    "workers",
                    where="baseline_reference.launch.multi_node",
                    errors=errors,
                    allow_empty=False,
                )


# -------------------------------------------------------- measurement_protocol

_BENCH_PROTOCOL_REF_KEYS = frozenset({"tool", "tool_version", "spec_file"})
_SPEC_FILE_KEYS = frozenset({"path", "sha256"})


def _check_bench_protocol(value: Any, *, errors: list[FieldError]) -> None:
    """bench_protocol 两形：引用形（量具口径外挂 run 级 spec）或内联形（存量 run）。

    引用形＝``{tool, tool_version, spec_file{path, sha256}}`` 封闭键——spec
    冻结件不在 brief 里、只带指针与内容指纹；内联形＝带非空 ``tool`` 的量具
    参数字典（值映射面有意开放，照录于此）。
    """
    where = "measurement_protocol.bench_protocol"
    if not isinstance(value, dict):
        _err(errors, where, "bench_protocol", "类型应为对象（量具口径）")
        return
    if "spec_file" not in value:
        _check_str_at(value, "tool", where=where, errors=errors)
        return
    _reject_unknown(value, _BENCH_PROTOCOL_REF_KEYS, where=where, errors=errors)
    _require(value, ("tool", "tool_version", "spec_file"), where=where, errors=errors)
    _check_str_at(value, "tool", where=where, errors=errors)
    _check_str_at(value, "tool_version", where=where, errors=errors)
    spec_file = value.get("spec_file")
    file_where = f"{where}.spec_file"
    if not isinstance(spec_file, dict):
        _err(errors, where, "spec_file", "类型应为对象（{path, sha256}）")
        return
    _reject_unknown(spec_file, _SPEC_FILE_KEYS, where=file_where, errors=errors)
    _require(spec_file, ("path", "sha256"), where=file_where, errors=errors)
    _check_str_at(spec_file, "path", where=file_where, errors=errors)
    _check_str_at(spec_file, "sha256", where=file_where, errors=errors)


def _check_measurement_protocol(
    group: Any, *, path: str, errors: list[FieldError], deferred: bool
) -> None:
    """measurement_protocol：度量主权——告知判法、不交判权（量具对齐传实物）。"""
    if not isinstance(group, dict):
        _err(
            errors,
            path,
            "measurement_protocol",
            f"类型应为对象，实际为 {type(group).__name__}",
        )
        return
    _reject_unknown(group, _PROTOCOL_KEYS, where="measurement_protocol", errors=errors)

    judge = group.get("judge")
    if not isinstance(judge, dict):
        _err(errors, "measurement_protocol", "judge", "类型应为对象（终审判式）")
    else:
        _reject_unknown(
            judge, _JUDGE_KEYS, where="measurement_protocol.judge", errors=errors
        )
        _require(
            judge,
            ("metric", "op", "value"),
            where="measurement_protocol.judge",
            errors=errors,
        )
        _check_str_at(
            judge, "metric", where="measurement_protocol.judge", errors=errors
        )
        _check_str_at(judge, "op", where="measurement_protocol.judge", errors=errors)
        if deferred:
            if judge != {"metric": "throughput_qps", "op": ">", "value": None}:
                _err(errors, "measurement_protocol", "judge", "Kernel 缺测时吞吐判式须待定")
        else:
            _check_num_at(
                judge, "value", where="measurement_protocol.judge", errors=errors, low=0
            )

    _check_str_at(group, "scoring", where="measurement_protocol", errors=errors)
    _check_int_at(
        group, "warmup_runs", where="measurement_protocol", errors=errors, low=0
    )
    _check_int_at(
        group, "measure_runs", where="measurement_protocol", errors=errors, low=1
    )
    _check_bool_at(
        group, "golden_check", where="measurement_protocol", errors=errors
    )
    _check_bench_protocol(group.get("bench_protocol"), errors=errors)
    _check_str_at(
        group, "note", where="measurement_protocol", errors=errors, required=False
    )


# ----------------------------------------------------------- resource_grant


def _check_resource_grant(grant: Any, *, path: str, errors: list[FieldError]) -> None:
    """resource_grant：租借凭证恒必填（所有 agent 均为租借型）、关键键在场。

    凭证翻 ``nodes[]``（逐节点 {host, cards}——单机＝恰一项）＋
    ``service_ports`` 逐节点映射（{host: [port, …]}）。``lease_window_s``
    键位保留但可选：``null``＝不设租约上限（现行缺省）。租约窗＋
    ownership/release_terms/self_test 文字钉（数值位阶钉子：租借内自测数
    只作 internal_validation，终审归脊柱 pair）。
    """
    if grant is None:
        _err(
            errors,
            path,
            "resource_grant",
            "缺席（必填）——所有 agent 均为租借型，任务书必须带卡/端口/租期",
        )
        return
    if not isinstance(grant, dict):
        _err(
            errors,
            path,
            "resource_grant",
            f"应为租借凭证对象，实际为 {type(grant).__name__}",
        )
        return
    _reject_unknown(grant, _GRANT_KEYS, where="resource_grant", errors=errors)
    _require(
        grant,
        ("nodes", "service_ports", "ownership", "release_terms", "self_test"),
        where="resource_grant",
        errors=errors,
    )
    nodes = grant.get("nodes")
    if (
        not isinstance(nodes, list)
        or not nodes
        or any(not isinstance(n, dict) for n in nodes)
    ):
        _err(
            errors,
            "resource_grant",
            "nodes",
            "应为非空的对象列表（租借节点集——单机＝恰一项）",
        )
    else:
        for index, node in enumerate(nodes):
            where = f"resource_grant.nodes[{index}]"
            _reject_unknown(node, _GRANT_NODE_KEYS, where=where, errors=errors)
            _check_str_at(node, "host", where=where, errors=errors)
            _check_cards(node.get("cards"), where=where, errors=errors)
    ports = grant.get("service_ports")
    if not isinstance(ports, dict) or not ports:
        _err(
            errors,
            "resource_grant",
            "service_ports",
            "应为非空的对象（v1.2④——逐节点 {host: [port, …]}）",
        )
    else:
        for host, host_ports in ports.items():
            if not _is_str(host) or not isinstance(host_ports, list) or not host_ports or any(
                isinstance(p, bool) or not isinstance(p, int) or p < 0
                for p in host_ports
            ):
                _err(
                    errors,
                    "resource_grant",
                    "service_ports",
                    f"键 {host!r} 应映射非空的非负整数端口列表",
                )
    _check_int_at(
        grant,
        "lease_window_s",
        where="resource_grant",
        errors=errors,
        low=1,
        required=False,
        allow_none=True,
    )
    for key in ("ownership", "release_terms", "self_test"):
        _check_str_at(grant, key, where="resource_grant", errors=errors)


# ----------------------------------------------------------- shared_evidence


def _check_shared_evidence(
    group: Any, *, path: str, errors: list[FieldError]
) -> None:
    """shared_evidence：上一轮 subagent 输出的产物路径（五裁③——封闭键形）。

    ``{"prior_artifacts": [...]}`` 恰一键：上一轮域代理交回的产物件路径
    （主要 profiling 面；**首轮＝空数组**是合法形态——没有上一轮就没有先验）。
    脊柱自家的 hotspots 不在此段——经 ``read_only_paths`` 交付（先验与
    脊柱产物分家，插件侧不用猜哪个是谁的）。
    """
    if not isinstance(group, dict):
        _err(
            errors,
            path,
            "shared_evidence",
            f"类型应为对象，实际为 {type(group).__name__}",
        )
        return
    _reject_unknown(
        group, _SHARED_EVIDENCE_KEYS, where="shared_evidence", errors=errors
    )
    _require(group, ("prior_artifacts",), where="shared_evidence", errors=errors)
    artifacts = group.get("prior_artifacts")
    if not isinstance(artifacts, list) or any(
        not isinstance(p, str) for p in artifacts
    ):
        _err(
            errors,
            "shared_evidence",
            "prior_artifacts",
            "应为字符串列表（上一轮产物件路径；首轮＝空数组）",
        )


# ---------------------------------------------------------------- process


def _check_process(group: Any, *, path: str, errors: list[FieldError]) -> None:
    """process：作业场地＋进程契约——工作区/result 落位/只读白名单/墙钟/turns。

    ``deadline_wall_clock_s`` 键位保留但可选且允许 ``null``（不设墙钟上限，
    现行缺省）；``budget.max_turns`` 等其它预算面不受影响。
    """
    if not isinstance(group, dict):
        _err(errors, path, "process", f"类型应为对象，实际为 {type(group).__name__}")
        return
    _reject_unknown(group, _PROCESS_KEYS, where="process", errors=errors)
    if "budget_control" in group:
        from domain_agents.common.budget import validate_control
        try:
            validate_control(group["budget_control"])
        except ValueError as exc:
            errors.append(FieldError(path, "process.budget_control", str(exc)))
    if "round_budget" in group:
        from domain_agents.common.round_budget import validate_grant
        try:
            validate_grant(group["round_budget"])
        except ValueError as exc:
            errors.append(FieldError(path, "process.round_budget", str(exc)))

    _check_str_at(group, "workspace_dir", where="process", errors=errors)
    for key in ("scratch_dir", "evidence_dir"):
        _check_str_at(group, key, where="process", errors=errors, required=False)
    _check_str_at(group, "result_path", where="process", errors=errors)
    read_only = group.get("read_only_paths")
    if not isinstance(read_only, list) or any(
        not isinstance(p, str) for p in read_only
    ):
        _err(
            errors,
            "process",
            "read_only_paths",
            "类型应为字符串列表（读侧边界白名单）",
        )
    _check_int_at(
        group,
        "deadline_wall_clock_s",
        where="process",
        errors=errors,
        low=1,
        required=False,
        allow_none=True,
    )
    budget = group.get("budget")
    if not isinstance(budget, dict):
        _err(errors, "process", "budget", "类型应为对象（插件 LLM 面预算）")
    else:
        _reject_unknown(budget, _BUDGET_KEYS, where="process.budget", errors=errors)
        _check_int_at(
            budget, "max_turns", where="process.budget", errors=errors, low=1, allow_none=True
        )
    prior_state = group.get("prior_state")
    if prior_state is not None and not _is_str(prior_state):
        _err(
            errors,
            "process",
            "prior_state",
            f"续跑指针应为 null（首轮）或非空字符串（上一轮 result.json 路径"
            f"——五裁①后插件自管记忆，脊柱只转写指针不转写内容），"
            f"实际为 {type(prior_state).__name__}",
        )
    _check_time_budget(group, errors=errors)


def _check_time_budget(group: dict, *, errors: list[FieldError]) -> None:
    """time_budget：run 级时间账——常驻键，``null``＝本 run 不设预算墙。

    三键全必填（在场时）：``total_s`` 预算总量、``elapsed_s`` 已耗、
    ``remaining_disposable_s`` 可支配余量（已扣收尾窗与终审测量价）。
    余量允许为负（负值＝连收尾都吃紧，发车闸在脊柱侧已关——agent 读到
    负数即知「别开新工，收卷」）；总量/已耗不允许负。
    """
    where = "process"
    if "time_budget" not in group:
        _err(errors, where, "time_budget", "缺失（必填；不设预算墙写 null）")
        return
    budget = group["time_budget"]
    if budget is None:
        return
    if not isinstance(budget, dict):
        _err(
            errors,
            where,
            "time_budget",
            f"类型应为对象或 null（不设预算墙），实际为 {type(budget).__name__}",
        )
        return
    _reject_unknown(
        budget, _TIME_BUDGET_KEYS, where="process.time_budget", errors=errors
    )
    for key in ("total_s", "elapsed_s"):
        _check_num_at(
            budget, key, where="process.time_budget", errors=errors, low=0
        )
    if "remaining_disposable_s" not in budget:
        _err(
            errors,
            "process.time_budget",
            "remaining_disposable_s",
            "缺失（必填）",
        )
    else:
        value = budget["remaining_disposable_s"]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            _err(
                errors,
                "process.time_budget",
                "remaining_disposable_s",
                f"类型应为数值（秒；可为负＝连收尾都吃紧），"
                f"实际为 {type(value).__name__}",
            )
