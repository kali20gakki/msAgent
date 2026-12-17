"""域对外接口 v1.2 契约的往返钉死（SB2：1111 契约 §1/§2/§4＋11-12 五裁/v1.2）。

契约方向反转（11-11 裁）下的两个 JSON 面——handoff_brief（脊柱→插件委任状）
与 domain_result（插件→脊柱回账）——按 schema 往返钉死：

* **合法件过校验**，且 JSON dumps→loads 往返后仍过（封套要跨进程交接，
  序列化掉形态就是假合法）；
* **非法件被点名拒绝**（可操作的定位，不是一句「不合法」）——顶层/嵌套
  词表门、fail-closed 身份、status×proposals 交付纪律逐面钉；
* v1.2 三刀全在此钉：① 控制面出 v1（control/state_summary/requests/
  next_ideas 不在词表内——四动脊柱自判，五裁①）；② proposals 路径制
  （result 只带产物件路径，内容经装载器逐支解析——坏一支拒一支不拦
  整轮，五裁②）；③ shared_evidence 封闭键形 {prior_artifacts}（首轮＝
  空数组合法，五裁③）＋launch 段/nodes[] 多机坐标/iteration_log/
  best_round（1112①②④）。

每条纪律在契约档（docs/方案设计/tuner-域代理黑盒契约-schema-1111/-1112.md）
有明确来处，见各用例注记。SB2-4 参考插件（生产者）与验账器/装载器（消费者）
都以此为验收基准——schema 先落的意义就是后续件只填数据不改契约。
"""

from __future__ import annotations

import json

from tuner.domains import (
    BRIEF_TOP_LEVEL,
    DOMAIN_SLOT_NAMES,
    RESULT_TOP_LEVEL,
    validate_domain_brief,
    validate_domain_result,
)
from tuner.domains.result import (
    load_iteration_log,
    load_result_proposals,
    validate_domain_proposal,
)
from tuner.phases import model as pm

BRIEF_PATH = "domains/handoff_brief.json"
RESULT_PATH = "domains/domain_result.json"


def _fields(errors) -> set[str]:
    """出：错误字段名集合（按字段点名断言用）。"""
    return {e.field for e in errors}


# ---------------------------------------------------------------- §1 brief


def _brief() -> dict:
    """出：一份契约 §1 示例形态的完整合法 brief（提议型——grant 为 null）。

    v1.2 形态：hardware 翻 nodes[]（1112④）、baseline_reference 带 launch 段
    （1112①）、shared_evidence 封闭 {prior_artifacts}（五裁③）、prior_state＝
    指针（str|null）。v1 参考插件与真机首验都以它为往返基准。
    """
    return {
        "schema_version": "1.4",
        "brief_id": "brief-000042",
        "run_id": "tuner-Qwen3-30B-A3B-20261109005059",
        "domain": "serving",
        "cycle": {"macro_cycle": 0, "round": 3},
        "caller": "spine:tuner_orchestrator@ecf43482",
        "identity": {
            "model": {
                "name": "Qwen3-30B-A3B",
                "path": "/data/models/Qwen3-30B-A3B",
                "dtype": "bfloat16",
                "quantization": None,
                "parallelism": {"tp": 4, "ep": 0, "pp": 1},
            },
            "framework": {
                "name": "vllm-ascend",
                "versions": {
                    "vllm": "0.10.1",
                    "vllm_ascend": "0.10.1rc1",
                    "torch_npu": "2.5.1",
                    "cann": "8.2.RC1",
                },
            },
            "hardware": {
                "topology": "single_node",
                "nodes": [
                    {
                        "host": "115",
                        "role": "head",
                        "npu": "Ascend910B4",
                        "cards": [4, 5, 6, 7],
                        "memory_gb_per_card": 64,
                        "container": {
                            "image": "quay.io/ascend/vllm-ascend:v0.20.2rc1",
                            "name": "container_xm",
                        },
                    }
                ],
            },
        },
        "objective": {
            "user_goal": {
                "metric": "throughput_qps",
                "op": ">=",
                "value": 4250,
                "declared": True,
            },
            "maximize": "throughput_qps",
            "constraints": {
                "golden_pass_required": True,
                "no_regression_axes": ["ttft", "tpot"],
                "forbidden_changes": ["tp_degree", "dtype"],
                # v1.4：延迟 SLO 绝对上限（轴词封闭 ttft/tpot；空＝未声明）
                "latency_slo": {"ttft": 2500.0, "tpot": 90.0},
            },
        },
        "workload": {
            "isl": 8192,
            "osl": 1024,
            "conc": 32,
            "dataset_ref": "sha256:9f3f5…",
            "anchor_point": "115:cards-4-7",
        },
        "baseline_reference": {
            "effective_config": {
                "serving_flags": {
                    "max-num-batched-tokens": 8192,
                    "enable-prefix-caching": True,
                },
                "env": {"VLLM_USE_V1": "1"},
                "launch_recipe": "resolved.json@round-2",
                "code_edits": [],
            },
            # v1.2①：launch＝完整可复现起服面（指针之外给实物）
            "launch": {
                "argv": [
                    "vllm",
                    "serve",
                    "/data/models/Qwen3-30B-A3B",
                    "--port",
                    "8008",
                    "--tensor-parallel-size",
                    "4",
                ],
                "env": {"VLLM_USE_V1": "1"},
                "recipe_ref": "/data1/xm/orch-smoke/run/baseline/resolved.json",
                "multi_node": None,
            },
            "metrics": {"throughput_qps": 4012.3, "ttft_p99_ms": 214.5},
            "noise_band_pct": 0.76,
            "artifacts_dir": "round-2/baseline/",
        },
        "measurement_protocol": {
            "judge": {"metric": "throughput_qps", "op": ">=", "value": 4250},
            "scoring": "same-window same-machine pair, median of 3, candidate vs baseline",
            "warmup_runs": 1,
            "measure_runs": 3,
            "golden_check": True,
            "bench_protocol": {
                "tool": "aisbench",
                "num_prompts": 512,
                "random_ratio": 0.0,
                "seed": 42,
            },
            "note": "脊柱测量为唯一判定；代理自测数值仅作参考",
        },
        "resource_grant": {
            "nodes": [{"host": "115", "cards": [4, 5, 6, 7]}],
            "service_ports": {"115": [8008]},
            "lease_window_s": 14400,
            "ownership": "租借期内卡/端口/服务全权",
            "release_terms": "到期或交卷即收回；收回后验占用清零",
            "self_test": "租借内允许自测；数值只作 internal_validation，终审归脊柱 pair",
        },
        # 五裁③：封闭键形——上一轮产物路径（首轮＝空数组合法）
        "shared_evidence": {
            "prior_artifacts": [
                "domains/serving/c0-r1/proposals/prop-001.json",
                "domains/serving/c0-r1/evidence/profile.md",
            ],
        },
        "process": {
            "workspace_dir": "domains/serving/c0-r3/",
            "scratch_dir": "domains/serving/c0-r3/scratch/",
            "evidence_dir": "domains/serving/c0-r3/evidence/",
            "result_path": "domains/serving/c0-r3/result.json",
            "read_only_paths": ["hotspots.json", "resolved.json"],
            "deadline_wall_clock_s": 7200,
            "budget": {"max_turns": 80},
            # v1.4：run 级时间账（null＝不设预算墙）
            "time_budget": {
                "total_s": 28800.0,
                "elapsed_s": 9000.0,
                "remaining_disposable_s": 19200.0,
            },
            "prior_state": None,
        },
    }


def test_canonical_brief_round_trips_the_contract():
    """§1 示例形态的完整 brief 过校验，且 JSON 往返后仍过——封套要跨进程
    交接，序列化掉形态就是假合法（S1-5 收口门原文，SB2 按契约落点续钉）。"""
    brief = _brief()
    assert validate_domain_brief(brief, path=BRIEF_PATH) == []
    again = json.loads(json.dumps(brief, ensure_ascii=False))
    assert validate_domain_brief(again, path=BRIEF_PATH) == []


def test_brief_top_level_vocabulary_is_closed():
    """顶层词表封闭（§4）：十五键之外加键＝契约变更，须过 schema 评审——
    顶层各键各答一个不可合并的问题面，私加键就是私答一个问题。"""
    brief = _brief()
    brief["private_notes"] = {"x": 1}
    errors = validate_domain_brief(brief, path=BRIEF_PATH)
    assert _fields(errors) == {"private_notes"}


def test_every_brief_top_level_key_is_required():
    """十五键全必填：缺哪键点名哪键（缺失面不降级为警告——十段少一段，
    委任状就答不出那个问题面）。"""
    for key in BRIEF_TOP_LEVEL:
        brief = _brief()
        del brief[key]
        errors = validate_domain_brief(brief, path=BRIEF_PATH)
        assert key in _fields(errors), key


def test_wrong_schema_version_is_named_as_a_vocabulary_miss():
    """契约版本词表门：本脊柱只认 1.2——更版是契约变更，不是插件自由。"""
    brief = _brief()
    brief["schema_version"] = "1.1"
    errors = validate_domain_brief(brief, path=BRIEF_PATH)
    assert "schema_version" in _fields(errors)


def test_domain_must_be_in_the_slot_vocabulary():
    """domain＝槧位词表（域注册键或 ``"kernel"``——域/KERNEL 共用本 schema，
    合并自原 slot 字段的闭合词表校验；分型只在 resource_grant，不在此
    判）：词表外名字拒收。"""
    brief = _brief()
    brief["domain"] = "not-a-real-slot"
    errors = validate_domain_brief(brief, path=BRIEF_PATH)
    assert "domain" in _fields(errors)

    brief["domain"] = "quant"  # 词表内另一员同样合法
    assert validate_domain_brief(brief, path=BRIEF_PATH) == []


def test_versions_are_the_four_key_single_source_snapshot():
    """版本四键单源抄送 env_versions.json（§1 十段语义 1）：缺一键点名、
    加第五键拒收——口径漂移是归因四层缺陷的根，从源头杜绝。"""
    brief = _brief()
    del brief["identity"]["framework"]["versions"]["torch_npu"]
    errors = validate_domain_brief(brief, path=BRIEF_PATH)
    assert "torch_npu" in _fields(errors)

    brief = _brief()
    brief["identity"]["framework"]["versions"]["cuda"] = "12.4"
    errors = validate_domain_brief(brief, path=BRIEF_PATH)
    assert "cuda" in _fields(errors)


def test_hardware_is_nodes_keyed_with_flat_keys_retired():
    """v1.2④：hardware＝topology＋nodes[]（单机＝恰一项）——旧 flat 键
    （hardware.npu/hardware.cards）废弃：flat 形态点名拒、nodes 缺 host/
    cards 逐键点名、空 nodes 拒（空集等于不知道在哪干）。"""
    flat = _brief()
    flat["identity"]["hardware"] = {
        "npu": "Ascend910B4",
        "cards": [4, 5, 6, 7],
    }
    errors = validate_domain_brief(flat, path=BRIEF_PATH)
    fields = _fields(errors)
    assert "topology" in fields and "nodes" in fields

    broken = _brief()
    del broken["identity"]["hardware"]["nodes"][0]["host"]
    errors = validate_domain_brief(broken, path=BRIEF_PATH)
    assert "host" in _fields(errors)

    empty_nodes = _brief()
    empty_nodes["identity"]["hardware"]["nodes"] = []
    errors = validate_domain_brief(empty_nodes, path=BRIEF_PATH)
    assert "nodes" in _fields(errors)


def test_launch_section_is_the_reproducible_face():
    """v1.2①：launch 四键（argv 非空字符串列表/env/recipe_ref/multi_node）——
    指针之外给实物，插件不需要自己去猜怎么起服。argv 空/非字符串项/
    multi_node 非法形态逐面拒。"""
    brief = _brief()
    brief["baseline_reference"]["launch"]["argv"] = []
    errors = validate_domain_brief(brief, path=BRIEF_PATH)
    assert "argv" in _fields(errors)

    brief = _brief()
    brief["baseline_reference"]["launch"]["argv"] = ["vllm", 42]
    errors = validate_domain_brief(brief, path=BRIEF_PATH)
    assert "argv" in _fields(errors)

    brief = _brief()
    del brief["baseline_reference"]["launch"]["recipe_ref"]
    errors = validate_domain_brief(brief, path=BRIEF_PATH)
    assert "recipe_ref" in _fields(errors)

    multi = _brief()
    multi["baseline_reference"]["launch"]["multi_node"] = {
        "mechanism": "torchrun",
        "workers": [{"host": "115", "rank": 0}, {"host": "1.95", "rank": 1}],
    }
    assert validate_domain_brief(multi, path=BRIEF_PATH) == []


def test_a_declared_user_goal_needs_the_verdict_triple():
    """user_goal 声明了就要给全判式（metric/op/value）——declared=true 而
    判式残缺＝「达标线存在但不知道在哪」。"""
    brief = _brief()
    del brief["objective"]["user_goal"]["value"]
    errors = validate_domain_brief(brief, path=BRIEF_PATH)
    assert "value" in _fields(errors)


def test_an_undeclared_goal_walks_maximize():
    """未声明（declared:false）走 maximize（S2e 快速通道同构）——判式缺席
    不是错误，优化轴由 maximize 承载。"""
    brief = _brief()
    brief["objective"]["user_goal"] = {"declared": False}
    assert validate_domain_brief(brief, path=BRIEF_PATH) == []


def test_deferred_throughput_only_for_kernel_without_metrics():
    brief = _brief()
    brief["objective"]["user_goal"] = {"declared": False}
    brief["measurement_protocol"]["judge"] = {"metric": "throughput_qps", "op": ">", "value": None}
    brief["baseline_reference"]["metrics"] = {}
    assert validate_domain_brief(brief, path=BRIEF_PATH)
    brief["domain"] = "kernel"
    assert not validate_domain_brief(brief, path=BRIEF_PATH)
    brief["baseline_reference"]["metrics"] = {"throughput_qps": 100}
    assert validate_domain_brief(brief, path=BRIEF_PATH)


def test_effective_config_requires_all_four_faces():
    """起步面四面全必填（§1 十段语义 4）：flags/env/launch_recipe/code_edits
    缺一＝把调起者做过的搜索扔给域重爬一遍。"""
    brief = _brief()
    del brief["baseline_reference"]["effective_config"]["launch_recipe"]
    errors = validate_domain_brief(brief, path=BRIEF_PATH)
    assert "launch_recipe" in _fields(errors)


def test_resource_grant_is_mandatory_and_complete():
    """租借凭证恒必填（所有 agent 均为租借型）：六键全在场才合法；缺键、
    null、非对象形态一律拒——任务书没有卡/端口/租期，agent 无从开工。"""
    assert validate_domain_brief(_brief(), path=BRIEF_PATH) == []

    missing = _brief()
    missing["resource_grant"] = None
    errors = validate_domain_brief(missing, path=BRIEF_PATH)
    assert "resource_grant" in _fields(errors)
    assert any("必填" in e.message for e in errors if e.field == "resource_grant")

    broken = _brief()
    del broken["resource_grant"]["self_test"]
    errors = validate_domain_brief(broken, path=BRIEF_PATH)
    assert "self_test" in _fields(errors)

    malformed = _brief()
    malformed["resource_grant"] = "leased"
    errors = validate_domain_brief(malformed, path=BRIEF_PATH)
    assert "resource_grant" in _fields(errors)


def test_null_lease_and_deadline_are_legal():
    """不设租约上限：``resource_grant.lease_window_s`` 与
    ``process.deadline_wall_clock_s`` 为 ``null`` 是**显式合法值**（键保留、
    值 null）——不是「缺键」也不是坏值；整数形态照旧只收正整数。

    这是 handoff schema 侧的放行钉：0000 的旧口径把两键当正整数必填，
    会把「无墙钟」的 brief 整份拒掉，kernel 契约也就收不到。
    """
    brief = _brief()
    brief["resource_grant"]["lease_window_s"] = None
    brief["process"]["deadline_wall_clock_s"] = None
    assert validate_domain_brief(brief, path=BRIEF_PATH) == []

    # 键可选（缺席也合法——不设上限等价于没有这个面），在场则只收正整数/null
    absent = _brief()
    del absent["resource_grant"]["lease_window_s"]
    del absent["process"]["deadline_wall_clock_s"]
    assert validate_domain_brief(absent, path=BRIEF_PATH) == []

    for bad in (0, -1, True, "14400", 1.0):
        broken = _brief()
        broken["resource_grant"]["lease_window_s"] = bad
        assert "lease_window_s" in _fields(
            validate_domain_brief(broken, path=BRIEF_PATH)
        )
    for bad in (0, -1, True, "7200", 1.0):
        broken = _brief()
        broken["process"]["deadline_wall_clock_s"] = bad
        assert "deadline_wall_clock_s" in _fields(
            validate_domain_brief(broken, path=BRIEF_PATH)
        )


def test_shared_evidence_is_the_closed_prior_artifacts_face():
    """五裁③：shared_evidence＝恰一键 {prior_artifacts}（上一轮 subagent
    输出的产物路径；**首轮＝空数组合法**——没有上一轮就没有先验）；加键
    拒（先验生长面收进 schema 评审）；非字符串条目拒。"""
    brief = _brief()
    brief["shared_evidence"]["prior_artifacts"] = []  # 首轮合法
    assert validate_domain_brief(brief, path=BRIEF_PATH) == []

    smuggled = _brief()
    smuggled["shared_evidence"]["hotspots"] = {"top": []}  # v1.1 内层形已废
    errors = validate_domain_brief(smuggled, path=BRIEF_PATH)
    assert "hotspots" in _fields(errors)

    bad_entry = _brief()
    bad_entry["shared_evidence"]["prior_artifacts"] = [42]
    errors = validate_domain_brief(bad_entry, path=BRIEF_PATH)
    assert "prior_artifacts" in _fields(errors)


def test_latency_slo_is_a_closed_axis_vocabulary_with_positive_limits():
    """v1.4 ``objective.constraints.latency_slo``：常驻键、轴词封闭、值正数。

    轴词一上来就封死（与相对回归轴的「未知轴记档不拦人」v1 旧口径分家）：
    那条是历史面的宽容，这是新键——写错轴名会让「设了 SLO」在判卷侧静默
    落空，正是「配了却不生效」的无声形态。
    """
    missing = _brief()
    del missing["objective"]["constraints"]["latency_slo"]
    assert "latency_slo" in _fields(validate_domain_brief(missing, path=BRIEF_PATH))

    undeclared = _brief()
    undeclared["objective"]["constraints"]["latency_slo"] = {}
    assert validate_domain_brief(undeclared, path=BRIEF_PATH) == []

    for bad in ({"itl": 50.0}, {"ttft_ms": 100.0}):
        brief = _brief()
        brief["objective"]["constraints"]["latency_slo"] = bad
        errors = validate_domain_brief(brief, path=BRIEF_PATH)
        assert errors and any("轴名不在词表内" in e.message for e in errors)

    for bad_value in ("2500", 0, -1, True):
        brief = _brief()
        brief["objective"]["constraints"]["latency_slo"] = {"ttft": bad_value}
        assert validate_domain_brief(brief, path=BRIEF_PATH) != []


def test_time_budget_is_a_resident_key_with_a_null_for_no_budget_wall():
    """v1.4 ``process.time_budget``：常驻键，``null``＝本 run 不设预算墙；
    在场则三键全必填，余量允许为负（连收尾都吃紧的真实状态要能表达）。"""
    missing = _brief()
    del missing["process"]["time_budget"]
    assert "time_budget" in _fields(validate_domain_brief(missing, path=BRIEF_PATH))

    no_wall = _brief()
    no_wall["process"]["time_budget"] = None
    assert validate_domain_brief(no_wall, path=BRIEF_PATH) == []

    negative = _brief()
    negative["process"]["time_budget"]["remaining_disposable_s"] = -42.0
    assert validate_domain_brief(negative, path=BRIEF_PATH) == []

    for mutate in (
        lambda b: b["process"]["time_budget"].pop("total_s"),
        lambda b: b["process"]["time_budget"].update({"elapsed_s": -1}),
        lambda b: b["process"]["time_budget"].update({"lease_window_s": 100}),
        lambda b: b["process"].update({"time_budget": 7200}),
    ):
        brief = _brief()
        mutate(brief)
        assert validate_domain_brief(brief, path=BRIEF_PATH) != []


def test_nested_structural_keys_are_closed():
    """嵌套结构键一律拒（§4 verbatim——dsl 词表门同族）：identity.model/
    process.budget/objective.constraints/hardware 节点加结构键＝契约变更。
    这是与 S1-5「组内容忍」口径的分水岭——契约 §4 收严后的新律。"""
    for mutate in (
        lambda b: b["identity"]["model"].update({"host_kernel": "6.6.0"}),
        lambda b: b["process"]["budget"].update({"wall_clock_s": 7200}),
        lambda b: b["objective"]["constraints"].update({"budget_cap": 100}),
        lambda b: b["cycle"].update({"epoch": 2}),
        lambda b: b["identity"]["hardware"]["nodes"][0].update({"rack": "A1"}),
    ):
        brief = _brief()
        mutate(brief)
        errors = validate_domain_brief(brief, path=BRIEF_PATH)
        assert errors, "嵌套结构键必须被拒"
        assert all("词表" in e.message or "契约变更" in e.message for e in errors)


def test_open_value_maps_stay_open():
    """有意开放面（模块 docstring 照录）：值映射面——旗标名/轴名/量具参数名
    加键不是契约变更（schema 不偏科）；shared_evidence 已翻封闭（上用例钉）。"""
    brief = _brief()
    brief["baseline_reference"]["effective_config"]["serving_flags"][
        "tensor-parallel-size"
    ] = 4
    brief["baseline_reference"]["metrics"]["new_axis"] = 1.0
    brief["measurement_protocol"]["bench_protocol"]["extra_param"] = "x"
    assert validate_domain_brief(brief, path=BRIEF_PATH) == []


def test_prior_state_is_a_pointer_not_content():
    """五裁①：prior_state＝null（首轮）或非空字符串（上一轮 result.json
    路径——插件自管记忆，脊柱只转写指针不转写内容）；列表/对象/空串都拒。"""
    brief = _brief()
    brief["process"]["prior_state"] = ["not", "a", "pointer"]
    errors = validate_domain_brief(brief, path=BRIEF_PATH)
    assert "prior_state" in _fields(errors)

    brief["process"]["prior_state"] = {"next_ideas": ["merge policy"]}  # v1.1 对象形已废
    errors = validate_domain_brief(brief, path=BRIEF_PATH)
    assert "prior_state" in _fields(errors)

    brief["process"]["prior_state"] = "domains/serving/c0-r1/result.json"
    assert validate_domain_brief(brief, path=BRIEF_PATH) == []


# ---------------------------------------------------------------- §2 result


def _result() -> dict:
    """出：一份契约 §2 示例形态的完整合法 result（partial＋两提案路径＋迭代账）。

    v1.2 形态：proposals＝产物件**路径**列表（五裁②——内容在产物件里）；
    control/state_summary/requests 已出 v1（五裁①）；identity_echo 翻
    nodes[]（1112④）；iteration_log＝路径（1112②）；claimed_summary 带
    best_round。
    """
    return {
        "schema_version": "1.3",
        "brief_id": "brief-000042",
        "status": "partial",
        "status_detail": "预算尽：交付 2 提案，搜索空间尚余 3 支未扫",
        "identity_echo": {
            "model_name": "Qwen3-30B-A3B",
            "framework_name": "vllm-ascend",
            "framework_version": "0.10.1rc1",
            "nodes": [{"host": "115", "cards": [4, 5, 6, 7]}],
        },
        "proposals": [
            "proposals/prop-001.json",
            "proposals/prop-002.json",
        ],
        "iteration_log": "iteration_log.json",
        "claimed_summary": {
            "best_proposal_id": "prop-001",
            "claimed_e2e_delta_pct": 3.0,
            "claimed_vs": "baseline_reference",
            "best_round": 2,
        },
        "provenance": {
            "agent": {
                "name": "serving-config-plugin",
                "version": "0.1.0",
                "runtime": "claude-code-plugin",
            },
            "timing": {
                "started": "2026-11-11T09:00:00Z",
                "ended": "2026-11-11T10:41:00Z",
                "wall_clock_s": 6060,
                "turns_used": 78,
            },
            "budget_exhausted": True,
        },
    }


def _empty_result(status: str) -> dict:
    """出：空交付形态的 result（exhausted/failed/needs_input 用——提案路径空、
    claimed 归 null、迭代账缺席）。"""
    result = _result()
    result["status"] = status
    result["proposals"] = []
    result["claimed_summary"] = {
        "best_proposal_id": None,
        "claimed_e2e_delta_pct": None,
        "claimed_vs": None,
        "best_round": None,
    }
    result["iteration_log"] = None
    result.pop("status_detail", None)
    return result


def test_canonical_result_round_trips_the_contract():
    """§2 示例形态的完整 result 过校验，且 JSON 往返后仍过。"""
    result = _result()
    assert validate_domain_result(result, path=RESULT_PATH) == []
    again = json.loads(json.dumps(result, ensure_ascii=False))
    assert validate_domain_result(again, path=RESULT_PATH) == []


def test_result_top_level_vocabulary_is_closed():
    """顶层词表封闭（§4）：十键之外加键＝契约变更。"""
    result = _result()
    result["internal_notes"] = {"x": 1}
    errors = validate_domain_result(result, path=RESULT_PATH)
    assert _fields(errors) == {"internal_notes"}


def test_control_faces_are_out_of_the_vocabulary():
    """五裁①：control/state_summary/requests/next_ideas 已出 v1——四动由
    脊柱状态机按产物状态自行判定（状态切换权不来自插件申报）。携带即被
    词表门拒（误把 v1.1 形态交回来的插件会被点名，不是静默忽略）。"""
    for key in ("control", "state_summary", "requests", "next_ideas"):
        result = _result()
        result[key] = {"anything": True}
        errors = validate_domain_result(result, path=RESULT_PATH)
        assert key in _fields(errors), key


def test_result_required_keys_are_named_when_missing():
    """必填键缺席逐键点名（status_detail/iteration_log/private_state 容缺席
    ——依次：人可读补充／无内部迭代账的代理没有这个概念／无私载的代理
    没有自寄信）。"""
    for key in RESULT_TOP_LEVEL:
        if key in ("status_detail", "iteration_log", "private_state", "round_usage"):
            continue
        result = _result()
        del result[key]
        errors = validate_domain_result(result, path=RESULT_PATH)
        assert key in _fields(errors), key


def test_identity_echo_is_shape_checked_on_nodes():
    """identity_echo（v1.2④ nodes 形态——比对挂 v2 五裁⑤）：三键字符串＋
    nodes 非空（每节点 host 字符串、cards 非负整数列表）——回声残缺＝形状坏，
    schema 层照拒；与 brief 的**比对**不在此层（字段保留、脊柱不强制拒收）。"""
    for key in ("model_name", "framework_name", "framework_version", "nodes"):
        result = _result()
        del result["identity_echo"][key]
        errors = validate_domain_result(result, path=RESULT_PATH)
        assert key in _fields(errors), key

    result = _result()
    result["identity_echo"]["nodes"] = []  # 空 nodes＝不知道在哪干
    errors = validate_domain_result(result, path=RESULT_PATH)
    assert any(e.field == "nodes" for e in errors)

    result = _result()
    result["identity_echo"]["nodes"] = [{"host": "115", "cards": []}]
    errors = validate_domain_result(result, path=RESULT_PATH)
    assert any(e.field == "cards" for e in errors)


def test_status_is_a_five_value_closed_vocabulary():
    """status 五态封闭（§2 表——脊柱侧分流依据）：表外值点名拒，且不合法时
    不级联（status 是分流根，后续一致性无从谈起）。"""
    result = _result()
    result["status"] = "mostly_done"
    errors = validate_domain_result(result, path=RESULT_PATH)
    assert _fields(errors) == {"status"}


def test_iteration_log_is_a_path_or_null():
    """v1.2②：iteration_log＝null 或非空字符串（产物件路径，相对工作区）——
    容错解析在装载器（坏件记事件不拦终审），本层只钉指针形态。"""
    result = _result()
    result["iteration_log"] = None
    assert validate_domain_result(result, path=RESULT_PATH) == []

    result["iteration_log"] = 42
    errors = validate_domain_result(result, path=RESULT_PATH)
    assert "iteration_log" in _fields(errors)


def test_status_vs_proposals_delivery_discipline():
    """status×proposals 交付纪律（§2 表的 schema 面；proposals＝路径串列表）：
    completed/partial 必有提案；exhausted/failed/needs_input 必空——负结果
    不带半成品、缺料没开工、崩了的交付不可信（还有料可交就用 partial）。"""
    for status in ("completed", "partial"):
        result = _result()
        result["status"] = status
        result["proposals"] = []
        result["claimed_summary"] = {
            "best_proposal_id": None,
            "claimed_e2e_delta_pct": None,
            "claimed_vs": None,
            "best_round": None,
        }
        errors = validate_domain_result(result, path=RESULT_PATH)
        assert any(e.field == "proposals" and "矛盾" in e.message for e in errors), status

    for status in ("exhausted", "failed", "needs_input"):
        result = _result()  # 带两提案路径的完整件硬塞进空交付状态
        result["status"] = status
        errors = validate_domain_result(result, path=RESULT_PATH)
        assert any(e.field == "proposals" for e in errors), status


def test_proposal_paths_must_be_strings():
    """五裁②路径制的 schema 半边：proposals[] 每条＝非空字符串路径（产物件
    相对工作区）；嵌对象（v1.1 内联形态）＝逐条点名拒。"""
    result = _result()
    result["proposals"] = [{"id": "prop-001"}]  # v1.1 内联形态
    errors = validate_domain_result(result, path=RESULT_PATH)
    assert any(e.field == "proposals[0]" for e in errors)

    result = _result()
    result["proposals"] = "proposals/prop-001.json"  # 裸字符串也不是列表
    errors = validate_domain_result(result, path=RESULT_PATH)
    assert "proposals" in _fields(errors)


def test_claimed_summary_shapes():
    """claimed_summary（v1.2② best_round 入列）：best_round null 或 ≥1 整数
    （0/布尔/字符串拒）；best_proposal_id/claimed_vs null 或非空字符串。
    与本次交付的关联核对挂 v2（五裁⑤——claims 是诊断列不是门）。"""
    result = _result()
    result["claimed_summary"]["best_round"] = 0
    errors = validate_domain_result(result, path=RESULT_PATH)
    assert "best_round" in _fields(errors)

    result = _result()
    result["claimed_summary"]["best_round"] = True
    errors = validate_domain_result(result, path=RESULT_PATH)
    assert "best_round" in _fields(errors)

    result = _result()
    result["claimed_summary"]["best_round"] = None  # 无迭代账＝null 合法
    assert validate_domain_result(result, path=RESULT_PATH) == []


def test_claimed_latency_gives_ttft_and_tpot_a_contract_slot():
    """claimed_latency（用户诉求 11-18）：TTFT/TPOT 声明面——缺席合法、
    在场查型、表外键拒。

    为什么要有这个位（真机 115 实证，run …20261117003803）：代理其实在测
    这两个轴（`evidence/pair/pair_result.json` 逐轮都有 mean_ttft_ms /
    mean_tpot_ms，两侧中位也算了），但 claimed_summary 只有一个吞吐口径的
    claimed_e2e_delta_pct，延迟**没有合法位置**——于是代理自造了
    `single_op_validation` 这类表外键来装，而表外键一律被拒收，真测出来的
    数字连带整卷一起被拒。给位置，不是放水：值仍逐个查型。
    """
    # 缺席合法（result 因此不更版——可选键是向后兼容的扩张）
    result = _result()
    assert "claimed_latency" not in result["claimed_summary"]
    assert validate_domain_result(result, path=RESULT_PATH) == []

    # 显式 null 也合法（「没测」）
    result = _result()
    result["claimed_summary"]["claimed_latency"] = None
    assert validate_domain_result(result, path=RESULT_PATH) == []

    # 完整形：候选侧两轴＋基线侧同轴＋降幅＋口径说明
    result = _result()
    result["claimed_summary"]["claimed_latency"] = {
        "ttft_ms": 101.3,
        "tpot_ms": 10.9,
        "baseline_ttft_ms": 110.2,
        "baseline_tpot_ms": 10.65,
        "ttft_reduction_pct": 8.1,
        "tpot_reduction_pct": -2.3,  # 负＝变慢，合法声明（符号不约束）
        "measured_vs": "same-window sequential pair, 4 base / 5 cand rounds",
    }
    assert validate_domain_result(result, path=RESULT_PATH) == []

    # 表外键拒（自造字段正是这刀要消灭的形态）
    result = _result()
    result["claimed_summary"]["claimed_latency"] = {
        "ttft_ms": 101.3,
        "single_op_validation": {"whatever": 1},
    }
    errors = validate_domain_result(result, path=RESULT_PATH)
    assert errors and any("词表" in e.message for e in errors)

    # 毫秒位查型：字符串/布尔/负数拒
    for bad in ("101.3", True, -1):
        result = _result()
        result["claimed_summary"]["claimed_latency"] = {"ttft_ms": bad}
        assert validate_domain_result(result, path=RESULT_PATH) != [], bad

    # 整段给成非对象＝拒
    result = _result()
    result["claimed_summary"]["claimed_latency"] = 10.9
    assert "claimed_latency" in _fields(
        validate_domain_result(result, path=RESULT_PATH)
    )


def test_claimed_throughput_gives_the_absolute_numbers_a_slot():
    """claimed_throughput（用户诉求 11-19）：吞吐绝对读数的声明位——缺席合法、
    在场查型、表外键拒。

    为什么要有这个位（联调 run …20261118-153829 实证）：代理测出来的是一对
    绝对值（`AISBench adjacent pair 157.33 -> 169.78 qps (+7.91%)`），而
    claimed_summary 只有 claimed_e2e_delta_pct 这个**百分比**位——两个绝对
    读数无处可放，于是代理把基线值塞进 claimed_vs 的自由文本
    （"same-window AISBench baseline (base-r2, 157.33 qps) on card 8"），
    候选的 169.78 qps 在交卷件里一个字都没留。塞进自由文本的数字机器读不出，
    等于只在人眼前存在。与 claimed_latency 同族的缺口。
    """
    # 缺席合法（可选键＝向后兼容扩张，result 不更版）
    result = _result()
    assert "claimed_throughput" not in result["claimed_summary"]
    assert validate_domain_result(result, path=RESULT_PATH) == []

    # 显式 null 也合法（「没测」）
    result = _result()
    result["claimed_summary"]["claimed_throughput"] = None
    assert validate_domain_result(result, path=RESULT_PATH) == []

    # 完整形＝真机那对读数：候选＋基线＋口径说明
    result = _result()
    result["claimed_summary"]["claimed_throughput"] = {
        "throughput_qps": 169.78,
        "baseline_throughput_qps": 157.33,
        "measured_vs": "same-window AISBench adjacent pair on card 8",
    }
    assert validate_domain_result(result, path=RESULT_PATH) == []

    # 百分比只有 claimed_e2e_delta_pct 一个位置：本段再开一个百分比键＝表外拒
    # （两个可独立填写的百分比迟早互相矛盾，对不上时无判据可裁）
    result = _result()
    result["claimed_summary"]["claimed_throughput"] = {
        "throughput_qps": 169.78,
        "gain_pct": 7.91,
    }
    errors = validate_domain_result(result, path=RESULT_PATH)
    assert errors and any("词表" in e.message for e in errors)

    # 吞吐位查型：字符串/布尔/负数拒
    for bad in ("169.78", True, -1):
        result = _result()
        result["claimed_summary"]["claimed_throughput"] = {"throughput_qps": bad}
        assert validate_domain_result(result, path=RESULT_PATH) != [], bad

    # 0 合法（真有一次都没跑完的形态，不当坏值拦）
    result = _result()
    result["claimed_summary"]["claimed_throughput"] = {"throughput_qps": 0}
    assert validate_domain_result(result, path=RESULT_PATH) == []

    # 整段给成非对象＝拒
    result = _result()
    result["claimed_summary"]["claimed_throughput"] = 169.78
    assert "claimed_throughput" in _fields(
        validate_domain_result(result, path=RESULT_PATH)
    )


def test_provenance_is_the_audit_face():
    """provenance（§2——审计面）：agent 三键/ timing 四键 / budget_exhausted
    逐面必填——起止/墙钟/turns 是预算账本扣账依据。"""
    result = _result()
    del result["provenance"]["timing"]["wall_clock_s"]
    del result["provenance"]["budget_exhausted"]
    errors = validate_domain_result(result, path=RESULT_PATH)
    assert {"wall_clock_s", "budget_exhausted"} <= _fields(errors)


def test_flat_provenance_is_rejected():
    """审计信息须分成 agent 与 timing 两段，平铺字段不能漏过校验。"""
    result = _result()
    result["provenance"] = {
        "runtime": "claude",
        "wall_clock_s": 10,
        "turns_used": 2,
        "budget_exhausted": False,
    }
    errors = validate_domain_result(result, path=RESULT_PATH)
    assert {"runtime", "wall_clock_s", "turns_used", "agent", "timing"} <= _fields(errors)





# ------------------------------------------------------- §2.1 提案产物件（单支）


def _proposal() -> dict:
    """出：一支契约 §2.1 形态的合法提案产物件（kind=serving_flags）。"""
    return {
        "id": "prop-001",
        "priority": 1,
        "title": "max-num-batched-tokens 8192→16384",
        "kind": "serving_flags",
        "change": {
            "serving_flags": {"max-num-batched-tokens": 16384},
            "env": {},
            "files": [],
        },
        "rationale": "decode 侧带宽瓶颈（hotspots #1 GroupedMatmul 29.93%），"
        "批深度不足放大权重搬运占比",
        "evidence_refs": ["shared_evidence.prior_artifacts[0]"],
        "expected_effect": {
            "metric": "throughput_qps",
            "delta_pct": 3.0,
            "confidence": "medium",
            "conditions": "conc>=16 时成立；小 conc 可能回退",
        },
        "internal_validation": {
            "self_tested": False,
            "protocol": None,
            "observed": None,
        },
        "reversible": True,
        "artifacts": ["evidence/prop-001/analysis.md"],
    }


def test_proposal_artifact_round_trips():
    """§2.1 产物件过校验且 JSON 往返仍过——路径制下这就是提案的契约面。"""
    proposal = _proposal()
    assert validate_domain_proposal(proposal, path="proposals/prop-001.json") == []
    again = json.loads(json.dumps(proposal, ensure_ascii=False))
    assert validate_domain_proposal(again, path="proposals/prop-001.json") == []


def test_proposal_kind_must_match_a_non_empty_change_face():
    """kind×change 非空对齐：声明的变更面必须有内容（空 delta 不是变更）；
    config_snapshot 三面全空同样拒——完整生效面至少一面有内容。三面缺一
    拒（apply 面不猜）。"""
    proposal = _proposal()
    proposal["change"]["serving_flags"] = {}  # kind=serving_flags
    errors = validate_domain_proposal(proposal, path="p.json")
    assert any(e.field == "serving_flags" and "空 delta" in e.message for e in errors)

    proposal = _proposal()
    proposal["kind"] = "env"
    proposal["change"]["env"] = {}
    errors = validate_domain_proposal(proposal, path="p.json")
    assert any(e.field == "env" and "空 delta" in e.message for e in errors)

    snapshot = _proposal()
    snapshot["kind"] = "config_snapshot"
    snapshot["change"] = {"serving_flags": {}, "env": {}, "files": []}
    errors = validate_domain_proposal(snapshot, path="p.json")
    assert any(e.field == "config_snapshot" and "全空" in e.message for e in errors)

    missing_face = _proposal()
    del missing_face["change"]["env"]  # 三面缺一
    errors = validate_domain_proposal(missing_face, path="p.json")
    assert "env" in _fields(errors)


def test_files_entries_need_hex64_sha256():
    """files[].sha256 十六进制 64 位（§4——防篡改门家族，防的是交付后被换件）：
    短值/大写/非字符串逐面拒；合法 hex64 过（content 缺席＝apply 面走
    artifacts 取件，合法形态）。"""
    for bad in ("abc123", "A" * 64, 42, None):
        proposal = _proposal()
        proposal["kind"] = "files"
        proposal["change"]["files"] = [{"path": "vllm/config.py", "sha256": bad}]
        errors = validate_domain_proposal(proposal, path="p.json")
        assert any(e.field == "sha256" for e in errors), bad

    proposal = _proposal()
    proposal["kind"] = "files"
    proposal["change"]["files"] = [
        {
            "path": "vllm/config.py",
            "sha256": "a" * 64,
            "content": "+MAX_NUM_BATCHED_TOKENS = 16384\n",
        }
    ]
    assert validate_domain_proposal(proposal, path="p.json") == []


def test_expected_effect_faces():
    """expected_effect（§2/§4）：delta_pct 数值非字符串；confidence 封闭枚举
    high/medium/low；conditions 字符串可为空（有条件成立的提案不冤杀）。"""
    proposal = _proposal()
    proposal["expected_effect"]["delta_pct"] = "3.0"
    errors = validate_domain_proposal(proposal, path="p.json")
    assert any(e.field == "delta_pct" for e in errors)

    proposal = _proposal()
    proposal["expected_effect"]["confidence"] = "certain"
    errors = validate_domain_proposal(proposal, path="p.json")
    assert any(e.field == "confidence" for e in errors)


def test_self_tested_claims_need_protocol_and_observed():
    """internal_validation（§2——允许自证、标非权威）：self_tested=true 须给
    protocol（跑了什么量具）与 observed（观测数落这里）——没跑过就别自称自证。"""
    proposal = _proposal()
    proposal["internal_validation"] = {
        "self_tested": True,
        "protocol": None,
        "observed": None,
    }
    errors = validate_domain_proposal(proposal, path="p.json")
    assert {e.field for e in errors} >= {"protocol", "observed"}

    proposal["internal_validation"] = {
        "self_tested": True,
        "protocol": "aisbench pair, median of 3",
        "observed": {"delta_pct": 2.4},
    }
    assert validate_domain_proposal(proposal, path="p.json") == []


# --------------------------------------------------- §2.2 路径制装载（五裁②）


def _write_workspace(tmp_path, artifacts: dict[str, object]) -> None:
    """把 artifacts 名→内容落进临时工作区（路径制装载的坐标系锚点）。"""
    for name, payload in artifacts.items():
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            payload if isinstance(payload, str) else json.dumps(payload),
            encoding="utf-8",
        )


def test_loader_takes_good_artifacts_in_listed_order(tmp_path):
    """路径制装载：好支按 proposals 原序出（次序归 ordered_proposals 排），
    相对路径锚工作区（开放点八——同容器坐标系）。"""
    workspace = tmp_path / "ws"
    _write_workspace(
        workspace,
        {
            "proposals/prop-001.json": _proposal(),
            "proposals/prop-002.json": {
                **_proposal(),
                "id": "prop-002",
                "priority": 2,
            },
        },
    )
    result = _result()
    good, rejected = load_result_proposals(workspace, result)
    assert [p["id"] for p in good] == ["prop-001", "prop-002"]
    assert rejected == []


def test_loader_rejects_one_bad_artifact_without_blocking_the_round(tmp_path):
    """五裁②核心：坏一支拒一支不拦整轮——读不出/非 JSON/验不过逐支记
    {path, errors}，好支照常进场。"""
    workspace = tmp_path / "ws"
    _write_workspace(
        workspace,
        {
            "proposals/prop-001.json": _proposal(),
            "proposals/prop-002.json": "not json at all {",
            "proposals/prop-003.json": json.dumps(
                {"id": "prop-003"}  # 缺一堆必填键
            ),
        },
    )
    result = _result()
    result["proposals"] = [
        "proposals/prop-001.json",
        "proposals/prop-002.json",
        "proposals/prop-003.json",
        "proposals/missing.json",
    ]
    good, rejected = load_result_proposals(workspace, result)
    assert [p["id"] for p in good] == ["prop-001"]
    assert [r["path"] for r in rejected] == [
        "proposals/prop-002.json",
        "proposals/prop-003.json",
        "proposals/missing.json",
    ]
    assert all(r["errors"] for r in rejected)


def test_loader_enforces_cross_artifact_uniqueness(tmp_path):
    """跨支唯一性（装载层单点——五裁②）：id 重复/priority 重复＝后来者拒收
    记账，不拦先到者；单支校验（validate_domain_proposal）不管跨支。"""
    proposal_a = _proposal()
    proposal_b = {**_proposal(), "priority": 2}
    assert validate_domain_proposal(proposal_b, path="b.json") == []

    workspace = tmp_path / "ws"
    _write_workspace(
        workspace,
        {
            "proposals/dup-id.json": proposal_b,  # 与 a 同 id
            "proposals/ok.json": {
                **_proposal(),
                "id": "prop-002",
                "priority": 3,
            },
            "proposals/a.json": proposal_a,
        },
    )
    result = _result()
    result["proposals"] = [
        "proposals/a.json",
        "proposals/dup-id.json",
        "proposals/ok.json",
    ]
    good, rejected = load_result_proposals(workspace, result)
    assert [p["id"] for p in good] == ["prop-001", "prop-002"]
    assert [r["path"] for r in rejected] == ["proposals/dup-id.json"]
    assert any("id" in e for e in rejected[0]["errors"])

    # priority 重复同款：后来者拒
    workspace2 = tmp_path / "ws2"
    _write_workspace(
        workspace2,
        {
            "proposals/a.json": proposal_a,
            "proposals/dup-prio.json": {
                **_proposal(),
                "id": "prop-002",
                "priority": 1,
            },
        },
    )
    result2 = _result()
    result2["proposals"] = ["proposals/a.json", "proposals/dup-prio.json"]
    good2, rejected2 = load_result_proposals(workspace2, result2)
    assert [p["id"] for p in good2] == ["prop-001"]
    assert any(
        "priority" in e for e in rejected2[0]["errors"]
    )


def test_loader_accepts_absolute_paths(tmp_path):
    """绝对路径原样用（崩恢复/人工拼接件的容错面——契约开放点八）。"""
    artifact = tmp_path / "elsewhere" / "prop-001.json"
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_text(json.dumps(_proposal()), encoding="utf-8")
    result = _result()
    result["proposals"] = [str(artifact)]
    good, rejected = load_result_proposals(tmp_path / "ws", result)
    assert [p["id"] for p in good] == ["prop-001"]
    assert rejected == []


def test_loader_rejects_non_string_entries(tmp_path):
    """proposals[] 条目非字符串（装载侧）：逐条记拒收（schema 层已点名过，
    装载器对绕过 schema 的件同样不炸）。"""
    workspace = tmp_path / "ws"
    result = _result()
    result["proposals"] = [{"id": "embedded"}, 42, None]
    good, rejected = load_result_proposals(workspace, result)
    assert good == []
    assert len(rejected) == 3
    assert all(r["errors"] for r in rejected)


# --------------------------------------------------- §2.3 iteration_log 容错解析


def test_iteration_log_summarizes_the_claims(tmp_path):
    """v1.2②：正常路径——rounds 计数、claimed_sum_pct＝数值型
    claimed_e2e_delta_pct 求和（三列对照的 Σ迭代自报列）、kept_count、
    best_round 透传。"""
    workspace = tmp_path / "ws"
    _write_workspace(
        workspace,
        {
            "iteration_log.json": {
                "rounds": [
                    {
                        "round": 1,
                        "claimed_e2e_delta_pct": 1.2,
                        "kept_internally": True,
                    },
                    {
                        "round": 2,
                        "claimed_e2e_delta_pct": 0.8,
                        "kept_internally": False,
                    },
                    {"round": 3},  # 无 claim＝不计入求和
                ],
                "best_round": 2,
            }
        },
    )
    result = _result()
    log = load_iteration_log(workspace, result)
    assert log["rounds"] == 3
    assert log["best_round"] == 2
    assert log["claimed_sum_pct"] == 2.0
    assert log["kept_count"] == 1
    assert log["path"] == "iteration_log.json"


def test_iteration_log_rolls_up_operator_level_performance_and_precision(tmp_path):
    """算子级面进摘要（用户裁 11-17：要能看到算子改动后的性能与精度）。

    摘要此前只有 rounds/best_round/claimed_sum_pct/kept_count，而
    ``claimed_e2e_delta_pct`` 由支持库恒写 None——「Σ迭代自报」这一列
    结构性恒空，读终报的人答不出「这轮试了几个候选、各自快了多少、精度
    过没过」。算子级与 E2E **分列**：算子快 20% 不等于 E2E 快 20%，混进
    一列会读成代理没做过的 E2E 声明。
    """
    workspace = tmp_path / "ws"
    _write_workspace(
        workspace,
        {
            "iteration_log.json": {
                "rounds": [
                    {
                        "round": 1,
                        "title": "candidate_bincount",
                        "kernel_avg_us": 820.5,
                        "kernel_delta_pct": 18.0,
                        "precision_pass": True,
                        "kept_internally": True,
                        "validation": "evidence/tests/candidate_bincount/validation.json",
                    },
                    {
                        "round": 2,
                        "title": "candidate_penalty",
                        "kernel_avg_us": 1010.0,
                        "kernel_delta_pct": -0.9,
                        "precision_pass": False,
                        "kept_internally": False,
                        "validation": "evidence/tests/candidate_penalty/validation.json",
                    },
                    {"round": 3, "title": "no-numbers"},  # 无算子读数＝不进算子表
                ],
                "best_round": 1,
            }
        },
    )
    log = load_iteration_log(workspace, _result())
    assert log["rounds"] == 3
    # E2E 列仍为 None（支持库不往里写算子级数字——口径不混）
    assert log["claimed_sum_pct"] is None
    # 算子级逐轮点名：只收有读数或有精度判读的轮
    assert [r["title"] for r in log["kernel_rounds"]] == [
        "candidate_bincount",
        "candidate_penalty",
    ]
    assert log["kernel_rounds"][0]["kernel_avg_us"] == 820.5
    assert log["kernel_rounds"][0]["precision_pass"] is True
    assert log["kernel_rounds"][0]["kept_internally"] is True
    assert log["kernel_rounds"][0]["validation"].endswith("validation.json")
    # 最好的算子级增益与精度未过轮数
    assert log["best_kernel_delta_pct"] == 18.0
    assert log["precision_failed_rounds"] == 1


def test_iteration_log_without_operator_fields_stays_quiet(tmp_path):
    """没交算子级读数的代理：算子表为空、两个汇总位为 None（不造数字）。"""
    workspace = tmp_path / "ws"
    _write_workspace(
        workspace,
        {
            "iteration_log.json": {
                "rounds": [{"round": 1, "claimed_e2e_delta_pct": 1.0}],
                "best_round": 1,
            }
        },
    )
    log = load_iteration_log(workspace, _result())
    assert log["kernel_rounds"] == []
    assert log["best_kernel_delta_pct"] is None
    assert log["precision_failed_rounds"] is None


def test_iteration_log_rolls_up_per_round_latency(tmp_path):
    """轮级延迟进脊柱摘要（用户裁 11-18）：逐行带出＋两轴最优降幅汇总。

    与 claimed_latency 的分工：那个是最佳候选一个点，这个是过程——吞吐涨了
    但 TPOT 一路抬，只有逐轮账看得出来（真机 pair 件逐轮都有这两个读数）。
    """
    workspace = tmp_path / "ws"
    _write_workspace(
        workspace,
        {
            "iteration_log.json": {
                "rounds": [
                    {
                        "round": 1,
                        "title": "cand-1",
                        "kernel_avg_us": 820.5,
                        "kernel_delta_pct": 18.0,
                        "ttft_ms": 101.3,
                        "tpot_ms": 10.9,
                        "ttft_reduction_pct": 8.076,
                        "tpot_reduction_pct": -2.3,
                    },
                    {
                        "round": 2,
                        "title": "cand-2",
                        "ttft_ms": 95.0,
                        "ttft_reduction_pct": 13.8,
                    },
                ],
                "best_round": 1,
            }
        },
    )
    log = load_iteration_log(workspace, _result())
    first, second = log["kernel_rounds"]
    assert first["ttft_ms"] == 101.3 and first["tpot_ms"] == 10.9
    assert first["ttft_reduction_pct"] == 8.076
    assert first["tpot_reduction_pct"] == -2.3
    # 只交了一轴的行不补另一轴
    assert "tpot_ms" not in second
    # 两轴各自取最优降幅（TPOT 只有一轮且为负，照录——不美化）
    assert log["best_ttft_reduction_pct"] == 13.8
    assert log["best_tpot_reduction_pct"] == -2.3


def test_iteration_log_without_latency_omits_the_rollup_keys(tmp_path):
    """一轮都没交延迟＝两个汇总键缺席（不造 0、不写 None 占位）。"""
    workspace = tmp_path / "ws"
    _write_workspace(
        workspace,
        {"iteration_log.json": {"rounds": [{"round": 1, "kernel_delta_pct": 5.0}]}},
    )
    log = load_iteration_log(workspace, _result())
    assert "best_ttft_reduction_pct" not in log
    assert "best_tpot_reduction_pct" not in log


def test_iteration_log_absent_is_legal(tmp_path):
    """无内部迭代账是合法形态（不是所有代理都内部迭代）——rounds=0 无 error。"""
    workspace = tmp_path / "ws"
    result = _result()
    result["iteration_log"] = None
    log = load_iteration_log(workspace, result)
    assert log == {"rounds": 0}


def test_iteration_log_bad_file_does_not_block(tmp_path):
    """坏件（读不出/形态不符）记 error 不拦终审——claim 诊断线永不进门。"""
    workspace = tmp_path / "ws"
    _write_workspace(workspace, {"iteration_log.json": "{ broken"})
    result = _result()
    log = load_iteration_log(workspace, result)
    assert log["rounds"] == 0
    assert "error" in log

    _write_workspace(workspace, {"iteration_log.json": json.dumps({"no_rounds": 1})})
    log = load_iteration_log(workspace, result)
    assert log["rounds"] == 0
    assert "error" in log


# ------------------------------------------------------------------ 槽位


def test_the_slot_vocabulary_stays_declared():
    """槽位词表声明先于使用（注册/相位/brief 三面公共键控位）：五名在场——
    词表不在场，接线窗就得现造名字，接口即漂移。hyperparam 随 S4a-7 入表
    （链位同步开放，1112 档 §8.2；framework 在表内、链位仍具名拒绝）；
    kernel 入表（P0）但不入链（它是入口/出口点，不是域链成员）。"""
    assert DOMAIN_SLOT_NAMES == (
        "framework",
        "serving",
        "quant",
        "hyperparam",
        "kernel",
    )


def test_chain_order_and_phase_names_are_pinned_together():
    """契约钉（model.py「两处词表由契约测试对账」注记的兑现面）：注册面
    链序（domains.registry）↔ 相位名映射（phases.model）同源对账——链序
    槽位逐一有相位名且可逆；framework/serving/quant 在槽位词表内、链序外
    （后两者没有自己的相位，故不在链上）。两处词表分居两包，靠本钉锁一致。"""
    from tuner.domains.registry import SLOT_CHAIN_ORDER

    assert SLOT_CHAIN_ORDER == tuple(pm.DOMAIN_PHASE_NAMES)
    for slot in SLOT_CHAIN_ORDER:
        assert pm.domain_phase_name(slot) == pm.DOMAIN_PHASE_NAMES[slot]
        assert pm.domain_slot_of(pm.DOMAIN_PHASE_NAMES[slot]) == slot
    # 11-25 量化前置：链序 quant→kernel→hyperparam；framework/serving 在
    # 链位词表外（无自己的相位＝无链位，参考桩与历史 brief 仍可用这两个键）
    assert set(DOMAIN_SLOT_NAMES) - set(SLOT_CHAIN_ORDER) == {"framework", "serving"}
    for name in pm.DOMAIN_PHASES:
        assert name in pm.PHASES, f"域相位 {name} 不在相位词表"
        assert pm.inner_of(name) is None, f"域相位 {name} 应外层直驻"


def test_registry_orders_the_chain_and_skips_unregistered_slots():
    """登记表时代：链序缺省调按 quant→kernel→hyperparam（未接入的链位跳过
    ——「按序缺省调」三裁②）。serving 参考桩仍在登记表里，但链位未开、
    不进 slots_in_order（永不派发）。"""
    from tuner.domains.registry import builtin_registry

    registry = builtin_registry()
    # 链序 quant→kernel→hyperparam（11-25 量化前置）
    assert registry.slots_in_order() == ("quant", "kernel", "hyperparam")
    assert registry.entry_for("serving") is not None, "参考桩仍在登记表（链位外）"
    assert "serving" not in registry.slots_in_order(), "链位未开＝不派发"
    assert registry.entry_for("quant") is not None, "量化域已接入（链首）"
    assert registry.entry_for("hyperparam").entry == "optix-agent"
    assert registry.entry_for("kernel") is not None, "kernel 恒在场（主流程）"
