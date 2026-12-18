"""brief 生成器与 result 验账器的测试（SB2-2/SB2-3：单源抄送与进场对账）。

三面钉（v1.2——11-12 五裁＋1112①②④ 后的形态）：

* **生成器↔校验器往返**——``build_domain_brief`` 的产物必须过
  ``validate_domain_brief``（校验器会拒的件，生成器就不该吐出来；这是
  S1-5「按本 schema 往返钉死」在生成侧的对应物）；
* **单源纪律**——版本四键归一、卡号坐标解析、flags 解析、装配期 fail-closed
  （缺关键面 ValueError，不生成半份 brief）；v1.2 增面：hardware 翻
  nodes[]＋anchor_point、launch 段直抄 serve_command、shared_evidence
  封闭 {prior_artifacts}（五裁③）、prior_state＝指针；
* **验账器（五裁⑤ 后的 v1 轻校验面）**——schema 委托＋分型纪律（租借型
  快照不拆支——kind 判读经路径制装载；注册形态×grant 段一致）。
  brief_id 对账与 identity_echo 比对**挂 v2**：字段保留、形状 schema 钉死，
  但 v1 不强制拒收（用户直裁「流程能通、校验面后补」——两钉在场为证）。
"""

from __future__ import annotations

import json

import pytest

from tuner.domains.brief import (
    DomainBriefSources,
    LeaseGrant,
    build_domain_brief,
    domain_round_dir,
    serving_flags_from_command,
)
from tuner.domains.handoff import validate_domain_brief
from tuner.domains.verify import verify_domain_result

RUN_DIR_STR = "/data1/xm/orch-smoke/tuner-Qwen3-30B-A3B-20261109005059"

RESOLVED = {
    "serve_command": [
        "vllm",
        "serve",
        "/data/models/Qwen3-30B-A3B",
        "--port",
        "8008",
        "--max-num-batched-tokens",
        "8192",
        "--enable-prefix-caching",
        "--tensor-parallel-size",
        "4",
    ],
    "port": 8008,
    "npu_devices": "4,5,6,7",
    "model_path": "/data/models/Qwen3-30B-A3B",
    "served_model_name": "Qwen3-30B-A3B",
    "env": {"VLLM_USE_V1": "1", "ASCEND_RT_VISIBLE_DEVICES": "4,5,6,7"},
    "aisbench_args": {
        "host": "127.0.0.1",
        "port": 8008,
        "model_name": "Qwen3-30B-A3B",
        "model_path": "/data/models/Qwen3-30B-A3B",
        "perf": {
            "num_prompts": 512,
            "batch_size": 32,
            "input_len": 8192,
            "output_len": 1024,
            "seed": 42,
            "temperature": 0,
        },
    },
}

# 真实落盘形态（executors/env.py::versions() 的产物）：版本键嵌在 values
# 子层、带后缀（夹具此前喂顶层无后缀形态掩盖了生产面装配必炸的真 bug，
# 1114 外部复核定谳；brief.py 的 _versions_from_snapshot 现读侧容两形）。
ENV_VERSIONS_DISK = {
    "captured_at": "2026-11-14T00:00:00+00:00",
    "values": {
        "torch_npu_version": "2.5.1",
        "vllm_version": "0.10.1",
        "vllm_ascend_version": "0.10.1rc1",
        "cann_version": "8.2.RC1",
    },
    "unknown": [],
}


def _sources(**overrides) -> DomainBriefSources:
    """出：一份齐备的单源输入（租借型缺省——分型退役后唯一形态，brief
    恒带租借凭证；覆盖项直传）。

    ``host`` 钉 "115"——宿主名是 v1.2④ nodes[]/anchor_point 的坐标面，
    不钉死就跟着测试机 hostname 摆。
    """
    defaults = dict(
        run_dir=RUN_DIR_STR,
        slot="hyperparam",
        macro_cycle=0,
        round_no=3,
        resolved=dict(RESOLVED),
        env_versions=dict(ENV_VERSIONS_DISK),
        npu_type="Ascend910B4",
        baseline_metrics={"throughput_qps": 4012.3, "ttft_p99_ms": 214.5},
        noise_band_pct=0.76,
        deadline_wall_clock_s=7200,
        max_turns=80,
        code_id="ecf43482",
        host="115",
        grant=LeaseGrant(cards=(4, 5, 6, 7), service_ports=(8008,), lease_window_s=3600),
    )
    defaults.update(overrides)
    return DomainBriefSources(**defaults)


# ---------------------------------------------------------------- 生成器


def test_built_brief_passes_the_contract_validator():
    """生成器↔校验器往返（S1-5 落点在生成侧的对应物）：装配产物过词表门，
    且 JSON 往返后仍过——封套要跨进程交接，序列化掉形态就是假合法。"""
    brief = build_domain_brief(_sources())
    assert validate_domain_brief(brief, path="domains/handoff_brief.json") == []
    again = json.loads(json.dumps(brief, ensure_ascii=False))
    assert validate_domain_brief(again, path="domains/handoff_brief.json") == []


def test_built_brief_carries_the_single_source_facts():
    """单源抄送逐面核：workload 抄 perf＋anchor_point（v1.2④ 单机坐标）、
    版本四键归一盘面键名、卡号坐标进 nodes[]、flags 从 serve_command 解析、
    env 直抄、run_id 取 run 目录名、launch 段直抄 serve_command（v1.2①）。"""
    brief = build_domain_brief(_sources())
    assert brief["workload"] == {
        "isl": 8192,
        "osl": 1024,
        "conc": 32,
        "anchor_point": "115:cards-4-7",
    }
    assert brief["identity"]["framework"]["versions"] == {
        "vllm": "0.10.1",
        "vllm_ascend": "0.10.1rc1",
        "torch_npu": "2.5.1",
        "cann": "8.2.RC1",
    }
    hardware = brief["identity"]["hardware"]
    assert hardware["topology"] == "single_node"
    assert len(hardware["nodes"]) == 1
    assert hardware["nodes"][0]["host"] == "115"
    assert hardware["nodes"][0]["cards"] == [4, 5, 6, 7]
    assert brief["identity"]["model"]["name"] == "Qwen3-30B-A3B"
    effective = brief["baseline_reference"]["effective_config"]
    assert effective["serving_flags"] == {
        "port": 8008,
        "max-num-batched-tokens": 8192,
        "enable-prefix-caching": True,
        "tensor-parallel-size": 4,
    }
    assert effective["env"]["VLLM_USE_V1"] == "1"
    launch = brief["baseline_reference"]["launch"]
    assert launch["argv"] == RESOLVED["serve_command"]
    assert launch["multi_node"] is None
    assert launch["recipe_ref"] == effective["launch_recipe"]
    assert brief["run_id"] == "tuner-Qwen3-30B-A3B-20261109005059"
    assert brief["measurement_protocol"]["bench_protocol"]["num_prompts"] == 512
    assert brief["measurement_protocol"]["bench_protocol"]["tool"] == "aisbench"


def test_launch_recipe_pointer_is_bound_into_read_only_paths():
    """起服完整性契约（§1 十段语义 4）：launch_recipe 指针必须进 read_only_paths
    ——指针不进白名单＝死链。生成器把两件事绑在同一处落，不靠调用方自觉。"""
    brief = build_domain_brief(_sources())
    recipe = brief["baseline_reference"]["effective_config"]["launch_recipe"]
    assert recipe in brief["process"]["read_only_paths"]
    # Windows 上 str(Path) 出反斜杠——归一后再判后缀
    assert recipe.replace("\\", "/").endswith("baseline/resolved.json")


def test_brief_id_is_deterministic_per_round():
    """brief_id 由 (slot, macro_cycle, round) 决定——同轮重生成（崩溃恢复
    重发车）不换对账键，result 对账跨重试稳定。先验面（prior_artifacts/
    read_only）变了也不换——它们是内容不是坐标。"""
    first = build_domain_brief(_sources())
    again = build_domain_brief(
        _sources(
            prior_artifacts=("domains/hyperparam/c0-r1/proposals/prop-001.json",),
        )
    )
    assert first["brief_id"] == again["brief_id"]
    assert first["brief_id"] == "brief-hyperparam-c0-r3"

    next_round = build_domain_brief(_sources(round_no=4))
    assert next_round["brief_id"] == "brief-hyperparam-c0-r4"


def test_prior_artifacts_flow_into_shared_evidence_and_read_only():
    """五裁③：prior_artifacts（上一轮 subagent 产物路径）双落
    shared_evidence＋read_only_paths（插件要读的东西必须进白名单——
    同一份数据两个消费面，一处组装）；prior_state 指针透传。锚定责任在
    调起方（handlers 传绝对路径），生成器原样直通不二次解析。"""
    prior = (
        "/data1/xm/orch-smoke/tuner-Qwen3-30B-A3B-20261109005059"
        "/domains/hyperparam/c0-r1/proposals/prop-001.json"
    )
    brief = build_domain_brief(
        _sources(
            prior_artifacts=(prior,),
            prior_state="domains/hyperparam/c0-r1/result.json",
        )
    )
    assert brief["shared_evidence"] == {"prior_artifacts": [prior]}
    assert brief["process"]["prior_state"] == "domains/hyperparam/c0-r1/result.json"
    assert prior in brief["process"]["read_only_paths"]
    # 预蒸馏热点榜单的注入口已退役：白名单里只有 resolved/基线/先验产物/量具
    # spec，没有脊柱二次加工的中间件
    assert not any(
        "hotspots" in path for path in brief["process"]["read_only_paths"]
    )


def test_prior_private_state_blind_forwards_into_read_only_only():
    """§2 段语义 4（SB2-2）：同域上轮 private_state 盲转——唯一落点＝
    read_only_paths（不解析、不校验、不进任何门；不设专属键位、不进
    shared_evidence——盲转通道不得变成域间暗道）；缺省＝缺席（无私载的
    代理合法形态）。"""
    pointer = (
        "/data1/xm/orch-smoke/tuner-Qwen3-30B-A3B-20261109005059"
        "/domains/hyperparam/c0-r1/evidence/_state.json"
    )
    brief = build_domain_brief(_sources(prior_private_state=pointer))
    assert pointer in brief["process"]["read_only_paths"]
    # 盲转边界：不产生任何其他键位（单消费者＝读侧白名单）
    assert "prior_private_state" not in brief["process"]
    assert brief["shared_evidence"] == {"prior_artifacts": []}
    # 去重面：与先验产物撞名不重复进
    dedup = build_domain_brief(
        _sources(prior_private_state=pointer, prior_artifacts=(pointer,))
    )
    assert dedup["process"]["read_only_paths"].count(pointer) == 1
    # 缺省缺席
    plain = build_domain_brief(_sources())
    assert not any(
        "_state.json" in p for p in plain["process"]["read_only_paths"]
    )


def test_input_side_zeroing_leaves_evidence_faces_empty():
    """输入侧清零（S1-5「未验证参考不进 brief」的承接面）：先验没点名就不进
    brief——生成器不自己翻 run 目录猜「什么算先验」（v1.2：shared_evidence
    封闭 {prior_artifacts}，首轮＝空数组合法）。"""
    brief = build_domain_brief(_sources())
    assert brief["shared_evidence"] == {"prior_artifacts": []}
    assert brief["process"]["prior_state"] is None
    # 零先验时白名单只剩指针类（recipe＋baseline 目录），无先验产物
    assert not any(
        "domains" in p.replace("\\", "/") for p in brief["process"]["read_only_paths"]
    )


def test_grant_section_is_always_present():
    """租借凭证的生成面（分型退役后恒租借型）：grant 段六键恒在场
    （v1.2④ 翻 nodes[]＋service_ports 逐节点映射；文字钉三枚照契约语言）。"""
    brief = build_domain_brief(_sources())
    grant = brief["resource_grant"]
    assert grant is not None
    assert grant["nodes"] == [{"host": "115", "cards": [4, 5, 6, 7]}]
    assert grant["service_ports"] == {"115": [8008]}
    assert grant["lease_window_s"] == 3600
    assert "终审归脊柱 pair" in grant["self_test"]
    assert validate_domain_brief(brief, path="domains/handoff_brief.json") == []


@pytest.mark.parametrize("slot", ["kernel", "quant", "hyperparam"])
def test_measurement_protocol_has_no_judge(slot):
    brief = build_domain_brief(_sources(slot=slot))
    assert brief["objective"]["user_goal"] == {"declared": False}
    assert "judge" not in brief["measurement_protocol"]
    assert not validate_domain_brief(brief, path="brief")
    brief["measurement_protocol"]["judge"] = {"metric": "throughput_qps", "op": ">", "value": 100}
    assert any(e.field == "judge" for e in validate_domain_brief(brief, path="brief"))


def test_explicit_goal_only_appears_in_objective():
    declared = build_domain_brief(
        _sources(user_goal=("throughput_qps", ">=", 4250.0))
    )
    assert declared["objective"]["user_goal"] == {
        "metric": "throughput_qps",
        "op": ">=",
        "value": 4250.0,
        "declared": True,
    }
    assert "judge" not in declared["measurement_protocol"]


def test_generation_fails_closed_on_broken_single_sources():
    """装配期 fail-closed：版本四键缺一、卡号坐标解析不出、模型身份不齐、
    serve_command 不成形（v1.2① launch.argv 单源）——ValueError，不生成
    半份 brief（校验器会拒的件，生成器就不该吐出来）。"""
    with pytest.raises(ValueError, match="env_versions"):
        build_domain_brief(
            _sources(env_versions={"vllm": "0.10.1"})  # 只剩一键
        )

    with pytest.raises(ValueError, match="npu_devices"):
        build_domain_brief(
            _sources(resolved={**RESOLVED, "npu_devices": "card-four"})
        )

    with pytest.raises(ValueError, match="model_path"):
        broken = dict(RESOLVED)
        broken.pop("model_path")
        broken.pop("served_model_name")
        build_domain_brief(_sources(resolved=broken))

    with pytest.raises(ValueError, match="serve_command"):
        broken = dict(RESOLVED)
        broken["serve_command"] = "not-a-list"
        build_domain_brief(_sources(resolved=broken))

    with pytest.raises(ValueError, match="相位词表"):
        build_domain_brief(_sources(slot="framework"))  # v1 链位未开


def test_versions_read_both_the_real_nested_form_and_the_flat_form():
    """生产雷回归钉（1114 外部复核定谳）：env.versions 执行器真实落盘形态
    （`{captured_at, values:{...带后缀}, unknown}`）必须装配成功——此前读侧
    只扫顶层、嵌套 values 子层永远拿不到，版本四键全缺必炸（kernel
    impl=agent 同函数同文件同病）。顶层扁平形（任何手工摆的老快照）同样
    要过——双向对照，防止「修一形破另一形」。"""
    real_disk_shape = {
        "captured_at": "2026-11-14T00:00:00+00:00",
        "values": {
            "torch_npu_version": "2.5.1",
            "vllm_version": "0.10.1",
            "vllm_ascend_version": "0.10.1rc1",
            "cann_version": "8.2.RC1",
        },
        "unknown": [],
    }
    brief = build_domain_brief(_sources(env_versions=real_disk_shape))
    assert brief["identity"]["framework"]["versions"] == {
        "vllm": "0.10.1",
        "vllm_ascend": "0.10.1rc1",
        "torch_npu": "2.5.1",
        "cann": "8.2.RC1",
    }

    flat_shape = {
        "torch_npu": "2.5.1",
        "vllm": "0.10.1",
        "vllm-ascend": "0.10.1rc1",
        "CANN": "8.2.RC1",
    }
    brief2 = build_domain_brief(_sources(env_versions=flat_shape))
    assert brief2["identity"]["framework"]["versions"] == brief["identity"][
        "framework"
    ]["versions"]


def test_serving_flags_parsing_faces():
    """flags 解析：entrypoint/位置参数跳过、值类型还原（int/float/bool/str）、
    裸开关＝True、非列表＝空面。"""
    assert serving_flags_from_command(
        ["vllm", "serve", "/m", "--port", "8008", "--ratio", "0.76",
         "--enable-x", "--name", "abc", "-short", "1"]
    ) == {
        "port": 8008,
        "ratio": 0.76,
        "enable-x": True,
        "name": "abc",
    }
    assert serving_flags_from_command("not-a-list") == {}
    assert serving_flags_from_command([]) == {}


def test_domain_round_dir_layout():
    """域轮工作区布局：run_dir/domains/<slot>/cN-rM——与 brief 的
    workspace/result 落位同源（result_path 验账回收的约定位置）。"""
    brief = build_domain_brief(_sources())
    workspace = domain_round_dir(RUN_DIR_STR, "hyperparam", 0, 3)
    assert brief["process"]["workspace_dir"] == str(workspace)
    assert brief["process"]["result_path"] == str(workspace / "result.json")


# ---------------------------------------------------------------- 验账器


def _proposal_artifact(*, kind: str = "config_snapshot", pid: str = "prop-001",
                       priority: int = 1) -> dict:
    """出：一支 §2.1 形态的提案产物件（写盘用——路径制装载的实体）。

    缺省 kind=config_snapshot：分型退役后交付单元恒为完整生效面快照。"""
    return {
        "id": pid,
        "priority": priority,
        "title": "max-num-batched-tokens 8192→16384",
        "kind": kind,
        "change": {
            "serving_flags": {"max-num-batched-tokens": 16384},
            "env": {},
            "files": [],
        },
        "rationale": "decode 侧带宽瓶颈",
        "evidence_refs": ["shared_evidence.prior_artifacts[0]"],
        "expected_effect": {
            "metric": "throughput_qps",
            "delta_pct": 3.0,
            "confidence": "medium",
            "conditions": "",
        },
        "internal_validation": {
            "self_tested": False,
            "protocol": None,
            "observed": None,
        },
        "reversible": True,
        "artifacts": [],
    }


def _result_from_brief(
    brief: dict, *, status: str = "partial"
) -> dict:
    """出：一份与 brief 对得上账的合法 v1.2 result（路径制——提案产物件
    写进 brief 自己的 workspace_dir，result 只带相对路径；echo 翻 nodes[]
    抄 brief.identity.hardware）。只测对账面，交付形态取最小合法面。"""
    from pathlib import Path

    workspace = Path(brief["process"]["workspace_dir"])
    proposals_dir = workspace / "proposals"
    proposals_dir.mkdir(parents=True, exist_ok=True)
    artifact = _proposal_artifact()
    (proposals_dir / "prop-001.json").write_text(
        json.dumps(artifact, ensure_ascii=False), encoding="utf-8"
    )
    node = brief["identity"]["hardware"]["nodes"][0]
    return {
        "schema_version": "1.3",
        "brief_id": brief["brief_id"],
        "status": status,
        "identity_echo": {
            "model_name": brief["identity"]["model"]["name"],
            "framework_name": brief["identity"]["framework"]["name"],
            "framework_version": brief["identity"]["framework"]["versions"][
                "vllm_ascend"
            ],
            "nodes": [{"host": node["host"], "cards": list(node["cards"])}],
        },
        "proposals": ["proposals/prop-001.json"],
        "iteration_log": None,
        "claimed_summary": {
            "best_proposal_id": "prop-001",
            "claimed_e2e_delta_pct": 3.0,
            "claimed_vs": "baseline_reference",
            "best_round": None,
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
            "budget_exhausted": False,
        },
    }


def _brief_on_disk(tmp_path) -> dict:
    """出：workspace 落在真实临时盘上的 brief（路径制装载要读盘——
    run_dir 钉 tmp_path，其余单源同 _sources）。"""
    return build_domain_brief(_sources(run_dir=tmp_path))


def test_a_matching_result_enters(tmp_path):
    """对得上账的回账进场（schema 委托＋分型纪律全过）——验账器只管
    「能不能进场」，后三步（逐支测/两列分记/控制面进决策机）在测量与
    决策面。"""
    brief = _brief_on_disk(tmp_path)
    result = _result_from_brief(brief)
    assert verify_domain_result(brief, result) == []


def test_collect_accepts_direct_snapshot_with_changed_network(tmp_path):
    from pathlib import Path

    brief = _brief_on_disk(tmp_path)
    brief["baseline_reference"]["launch"]["env"]["VLLM_HOST_IP"] = "192.0.2.1"
    result = _result_from_brief(brief)
    path = Path(brief["process"]["workspace_dir"]) / result["proposals"][0]
    proposal = json.loads(path.read_text(encoding="utf-8"))
    proposal["change"]["env"]["VLLM_HOST_IP"] = "192.0.2.2"
    path.write_text(json.dumps(proposal), encoding="utf-8")
    assert verify_domain_result(brief, result) == []


def test_brief_id_mismatch_is_tolerated_in_v1(tmp_path):
    """五裁⑤ 照录钉：brief_id 对账（非本次调起的产物——重试遗留/别 run/
    旧轮件）**挂 v2**——v1 不做输入/输出一致性校验，mismatch 不拒收。
    字段本身仍是 schema 必填（形状钉死在 test_domain_handoff），此钉在
    是为了 v2 落地对账时不无声翻面。"""
    brief = _brief_on_disk(tmp_path)
    result = _result_from_brief(brief)
    result["brief_id"] = "brief-hyperparam-c0-r2"  # 旧轮件
    assert verify_domain_result(brief, result) == []


def test_identity_echo_mismatch_is_tolerated_in_v1(tmp_path):
    """五裁⑤ 照录钉：identity_echo 比对**挂 v2**——v1 只钉形状（nodes 形
    在 schema 层），值不比对、不拒收。echo 里的 nodes[] 形状本身仍受
    schema 约束（缺键拒——test_domain_handoff 已钉）。"""
    brief = _brief_on_disk(tmp_path)
    wrong_model = _result_from_brief(brief)
    wrong_model["identity_echo"]["model_name"] = "Qwen3.5-35B-A3B"
    assert verify_domain_result(brief, wrong_model) == []


def test_schema_errors_flow_through_the_verifier(tmp_path):
    """schema 委托并轨：词表门/一致性硬规则的错误照同一份 FieldError 流
    回来（代理可修后重交——一个错误面，不搞两套对账）。样例＝status×
    proposals 交付纪律（exhausted 不许带提案）。"""
    brief = _brief_on_disk(tmp_path)
    result = _result_from_brief(brief)  # 带一支提案路径
    result["status"] = "exhausted"  # → 与交付面矛盾
    errors = verify_domain_result(brief, result)
    assert any(
        e.field == "proposals" and "不得携带提案" in e.message for e in errors
    )


def test_positive_delivery_must_be_one_snapshot(tmp_path):
    """交付纪律（开放点五）：交付单元＝快照不拆支——恰一支、
    kind=config_snapshot（kind 在产物件里，判读经路径制装载）；增量拆支
    交付点名拒、不可解析产物件 fail-closed 拒、单支但 kind 非 snapshot 拒。"""
    from pathlib import Path

    brief = _brief_on_disk(tmp_path)

    snapshot = _result_from_brief(brief)
    workspace = Path(brief["process"]["workspace_dir"])
    (workspace / "proposals" / "prop-001.json").write_text(
        json.dumps(
            {
                **_proposal_artifact(kind="config_snapshot"),
                "change": {
                    "serving_flags": {
                        "max-num-batched-tokens": 16384,
                        "port": 8008,
                    },
                    "env": {"VLLM_USE_V1": "1"},
                    "files": [],
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    assert verify_domain_result(brief, snapshot) == []

    split = _result_from_brief(brief)  # 增量拆支＝两支不合法
    (workspace / "proposals" / "prop-002.json").write_text(
        json.dumps(
            _proposal_artifact(pid="prop-002", priority=2), ensure_ascii=False
        ),
        encoding="utf-8",
    )
    split["proposals"] = [
        "proposals/prop-001.json",
        "proposals/prop-002.json",
    ]
    errors = verify_domain_result(brief, split)
    assert any(e.field == "proposals" and "不拆支" in e.message for e in errors)

    delta_single = _result_from_brief(brief)  # 单支但 kind 非 snapshot
    (workspace / "proposals" / "prop-001.json").write_text(
        json.dumps(_proposal_artifact(kind="serving_flags"), ensure_ascii=False),
        encoding="utf-8",
    )
    errors = verify_domain_result(brief, delta_single)
    assert any(e.field == "proposals" and "config_snapshot" in e.message for e in errors)

    unparseable = _result_from_brief(brief)  # 产物件读不出＝fail-closed
    (workspace / "proposals" / "prop-001.json").write_text(
        "{ broken", encoding="utf-8"
    )
    errors = verify_domain_result(brief, unparseable)
    assert any(e.field == "proposals" and "不拆支" in e.message for e in errors)


def test_negative_results_are_exempt_from_the_snapshot_discipline(tmp_path):
    """负结果（needs_input/exhausted/failed＝零提案）豁免快照纪律——
    零提案不变式归 schema 步把关。真机实锤（修复动机）：B29 兜底的
    exhausted 卷过了 launcher 与判定层，collect 却被纪律误判「验账不过」
    记了一笔失败账，靠判定层直读盘上文件救回。"""
    brief = _brief_on_disk(tmp_path)
    for status in ("needs_input", "exhausted", "failed"):
        result = _result_from_brief(brief, status=status)
        result["proposals"] = []
        result["status_detail"] = "负结果路径"
        assert verify_domain_result(brief, result) == [], status


def test_brief_without_grant_is_a_generation_bug(tmp_path):
    """brief 缺 resource_grant＝生成面 bug（分型退役后恒租借型、凭证恒
    在场），当场点名不进场。"""
    brief = _brief_on_disk(tmp_path)
    brief["resource_grant"] = None
    result = _result_from_brief(brief)
    errors = verify_domain_result(brief, result)
    assert any(
        e.field == "resource_grant" and "生成面 bug" in e.message for e in errors
    )


def test_private_state_pointer_shape_is_pinned_but_payload_stays_blind(tmp_path):
    """§2 段语义 4（SB2-2）：result.private_state＝载荷指针——契约只钉
    「null 或相对工作区的非空路径串」（缺席/null/相对＝合法；非串/绝对
    路径＝schema 错点名拒），载荷本体脊柱不解析不校验（盲转面在 handlers：
    坏路径＝无续跑记忆、代理自负其咎、不拦终审——故 verify 不查在场）。"""
    brief = _brief_on_disk(tmp_path)
    result = _result_from_brief(brief)
    assert "private_state" not in result  # 缺席合法（无私载）
    assert verify_domain_result(brief, result) == []

    result["private_state"] = None  # null 显式＝同样合法
    assert verify_domain_result(brief, result) == []

    result["private_state"] = "evidence/_state.json"  # 相对指针＝合法
    assert verify_domain_result(brief, result) == []
    # 载荷本体故意不落盘——verify 不查在场（盲；坏路径不拦终审）

    result["private_state"] = {"path": "evidence/_state.json"}  # 非串
    errors = verify_domain_result(brief, result)
    assert any(
        e.field == "private_state" and "载荷指针" in e.message for e in errors
    )

    result["private_state"] = "/abs/_state.json"  # POSIX 绝对形
    errors = verify_domain_result(brief, result)
    assert any(
        e.field == "private_state" and "相对工作区" in e.message for e in errors
    )

    result["private_state"] = "C:/state.json"  # Windows 盘符形
    errors = verify_domain_result(brief, result)
    assert any(
        e.field == "private_state" and "相对工作区" in e.message for e in errors
    )
