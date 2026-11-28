import json
import sys
from types import ModuleType

import pytest

from domain_agents.optix.pd_delivery import (
    archived_launch_plan,
    build_proposal,
    parameter_changes,
    role_env_changes,
    matches_tuner_workload,
    service_command_changes,
)
from tests.tuner.test_optix_benchmark_spec import _input, _make


def test_parameter_changes_preserve_absence_and_structured_values():
    before = {"remove": None, "change": {"a": 1}, "same": False}
    after = {"add": None, "change": {"a": 2}, "same": False}
    assert parameter_changes(before, after) == {
        "add": {"operation": "add", "winner": None},
        "remove": {"operation": "remove", "baseline": None},
        "change": {"baseline": {"a": 1}, "winner": {"a": 2}},
    }


def test_role_env_changes_distinguishes_roles_and_rejects_secret():
    def launch(flag, other):
        return {
            "config_toml": '[vllm_pd.env_prefill]\nFLAG = "role"\n[vllm_pd.env_decode]\nOTHER = "configured"\n',
            "nodes": [
                {
                    "role": "prefill",
                    "ssh_ip": "p",
                    "script": "p.sh",
                    "node_config": {"gpu_ids": [0], "env": {"FLAG": "node"}},
                },
                {"role": "decode", "ssh_ip": "d", "script": "d.sh", "node_config": {"gpu_ids": [1]}},
            ],
            "files": {
                "p.sh": f"export FLAG=role\nexport FLAG=node\nexport FLAG={flag}\n",
                "d.sh": f"export OTHER={other}\n",
            },
            "execution_record": {"parameter_plan": {"FLAG_prefill": {"position": "env", "value": flag}}},
        }

    before, after = launch("old", "same"), launch("new", "same")
    assert role_env_changes(before, after) == {
        'env.node.["prefill","p",null,[0],null].FLAG': {"baseline": "old", "winner": "new"},
    }
    after["config_toml"] += '[vllm_pd.env_proxy]\nAPI_KEY = "not-output"\n'
    after["files"]["p.sh"] += "export API_KEY=not-output\n"
    with pytest.raises(ValueError, match="credential"):
        role_env_changes(before, after)


def test_role_env_rejects_missing_or_dynamic_evidence():
    before = {
        "config_toml": '[vllm_pd.env_prefill]\nFLAG = "x"\n',
        "execution_record": {"parameter_plan": {}},
        "nodes": [{"role": "prefill", "ssh_ip": "p", "script": "p.sh", "node_config": {"gpu_ids": [0]}}],
        "files": {"p.sh": "export FLAG=old\n"},
    }
    after = {**before, "files": {"p.sh": 'export FLAG="$OTHER"\n'}}
    with pytest.raises(ValueError, match="not a verifiable literal"):
        role_env_changes(before, after)
    with pytest.raises(ValueError, match="per-node"):
        role_env_changes(before, {"config_toml": before["config_toml"], "execution_record": {"parameter_plan": {}}})


def test_node_override_prevents_false_role_environment_delta():
    nodes = [
        {"role": "prefill", "ssh_ip": "p", "script": "p.sh", "node_config": {"gpu_ids": [0], "env": {"FLAG": "node"}}}
    ]
    before = {
        "config_toml": '[vllm_pd.env_prefill]\nFLAG = "old-role"\n',
        "nodes": nodes,
        "files": {"p.sh": "export FLAG=node\n"},
        "execution_record": {"parameter_plan": {}},
    }
    after = {
        "config_toml": '[vllm_pd.env_prefill]\nFLAG = "new-role"\n',
        "nodes": nodes,
        "files": {"p.sh": "export FLAG=node\n"},
        "execution_record": {"parameter_plan": {}},
    }
    assert role_env_changes(before, after) == {}


def test_configured_environment_missing_from_script_is_not_silently_ignored():
    launch = {
        "config_toml": '[vllm_pd.env_prefill]\nFLAG = "present"\n',
        "execution_record": {"parameter_plan": {}},
        "nodes": [{"role": "prefill", "ssh_ip": "p", "script": "p.sh", "node_config": {}}],
        "files": {"p.sh": "vllm serve model\n"},
    }
    with pytest.raises(ValueError, match="missing from launch"):
        role_env_changes(launch, launch)


def test_env_rejects_later_environment_activation():
    launch = {
        "config_toml": '[vllm_pd.env_prefill]\nFLAG = "x"\n',
        "execution_record": {"parameter_plan": {}},
        "nodes": [{"role": "prefill", "ssh_ip": "p", "script": "p.sh", "node_config": {}}],
        "files": {"p.sh": "export FLAG=x\nsource other-env.sh\nvllm serve model\n"},
    }
    with pytest.raises(ValueError, match="changes its environment"):
        role_env_changes(launch, launch)


def test_restore_archived_scripts_only_for_the_bound_candidate(tmp_path):
    launch = {
        "archive_id": "attempt-1",
        "candidate_id": "winner",
        "config_toml": "[vllm_pd]",
        "config_sha256": "sha",
        "layout": {"P": 1},
    }
    folder = tmp_path / "pd_deployments" / "attempt-1"
    folder.mkdir(parents=True)
    path = folder / "deployment.json"
    archive = {**launch, "files": {"p.sh": "export FLAG=1"}}
    path.write_text(json.dumps(archive), encoding="utf-8")
    assert archived_launch_plan(tmp_path, launch) == archive
    archive["candidate_id"] = "other"
    path.write_text(json.dumps(archive), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        archived_launch_plan(tmp_path, launch)
    with pytest.raises(ValueError, match="valid archived attempt"):
        archived_launch_plan(tmp_path, {**launch, "archive_id": "../other"})


def test_concurrency_exploration_requires_matching_paired_verification():
    expected = {"concurrency": 4, "concurrency_range": None, "num_requests": 32}
    observed = {"concurrency": None, "concurrency_range": [2, 8], "num_requests": 32}
    assert not matches_tuner_workload(observed, expected, {"CONCURRENCY": 4}, {"CONCURRENCY": 4}, False)
    assert matches_tuner_workload(observed, expected, {"CONCURRENCY": 4}, {"CONCURRENCY": 4}, True)
    assert not matches_tuner_workload(observed, expected, {"CONCURRENCY": 4}, {"CONCURRENCY": 8}, True)


def test_changed_shared_command_fragments_are_returned():
    before = {"config_toml": '[vllm.command]\nothers = "--trust-remote-code"\n'}
    after = {"config_toml": '[vllm.command]\nothers = "--trust-remote-code --async-scheduling"\n'}
    assert service_command_changes(before, after) == {
        "command.vllm.others": {
            "baseline": "--trust-remote-code",
            "winner": "--trust-remote-code --async-scheduling",
        }
    }


def test_pd_delivery_exports_only_changed_parameters_and_real_gain(tmp_path, monkeypatch):
    brief, raw = _make(_input())
    brief["objective"] = {"maximize": "throughput_qps"}
    spec = tmp_path / "spec.json"
    spec.write_bytes(raw)
    brief["measurement_protocol"]["bench_protocol"]["spec_file"]["path"] = str(spec)
    brief["process"] = {"read_only_paths": [str(spec)]}
    run = tmp_path / "run"
    run.mkdir()
    benchmark = {
        "input_len_avg": 128,
        "output_len_avg": 32,
        "num_requests": 48,
        "concurrency": 4,
        "concurrency_range": None,
    }
    anchors = {
        "baseline": {
            "expected": {"params": {"MAX_NUM_SEQS_prefill": 8, "STATIC_decode": 4}, "benchmark_spec": benchmark},
            "launch_plan": {"layout": {"P": 1}},
        },
        "winner": {
            "expected": {
                "params": {"MAX_NUM_SEQS_prefill": 16, "STATIC_decode": 4},
                "benchmark_spec": benchmark,
                "config_sha256": "winner",
            },
            "launch_plan": {"layout": {"P": 1}},
        },
    }
    module = ModuleType("optix.optimizer.agentic.pd_evidence")
    module.verification_anchor = lambda root, side: anchors[side]
    for name in ("optix", "optix.optimizer", "optix.optimizer.agentic"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, "optix.optimizer.agentic.pd_evidence", module)
    verification = {
        "status": "verified",
        "winner_params": anchors["winner"]["expected"]["params"],
        "winner_config_sha256": "winner",
        "benchmark_spec": benchmark,
        "sides": {
            side: {
                "status": "verified",
                "measurements": [
                    {"performance": {"generate_speed": value}},
                    {"performance": {"generate_speed": value}},
                ],
            }
            for side, value in (("baseline", 100), ("winner", 120))
        },
    }
    (run / "pd_search_summary.json").write_text(json.dumps({"verification": verification}), encoding="utf-8")
    proposal = build_proposal(brief, tmp_path, run)
    assert proposal["change"]["pd_parameter_delta"] == {"MAX_NUM_SEQS_prefill": {"baseline": 8, "winner": 16}}
    assert proposal["expected_effect"]["delta_pct"] == pytest.approx(20)
    assert proposal["expected_effect"]["metric"] == "output_tokens_per_second"
    assert proposal["internal_validation"]["observed"]["metric"] == "output_tokens_per_second"
    assert "Tuner 尚未验收" in proposal["expected_effect"]["conditions"]
    anchors["baseline"]["expected"]["params"]["old_flag"] = True
    anchors["winner"]["expected"]["params"]["new_config"] = {"enabled": True}
    (run / "pd_search_summary.json").write_text(json.dumps({"verification": verification}), encoding="utf-8")
    proposal = build_proposal(brief, tmp_path, run)
    assert proposal["change"]["pd_parameter_delta"]["old_flag"] == {"operation": "remove", "baseline": True}
    assert proposal["change"]["pd_parameter_delta"]["new_config"] == {"operation": "add", "winner": {"enabled": True}}
    verification["status"] = "pending"
    (run / "pd_search_summary.json").write_text(json.dumps({"verification": verification}), encoding="utf-8")
    with pytest.raises(ValueError, match="verification is incomplete"):
        build_proposal(brief, tmp_path, run)

    # Once the budget expires, export the already measured search winner.
    monkeypatch.setenv("TUNER_OPTIX_DEADLINE_EPOCH", "1")
    anchors["winner"]["launch_plan"].update(
        purpose="search", outcome="measured", cleanup_confirmed=True, candidate_id="winner-1"
    )
    (run / "baseline.json").write_text("{}", encoding="utf-8")
    (run / "best_result.json").write_text(
        json.dumps(
            {
                "candidate_id": "winner-1",
                "source_ref": "results.round-1.json#trials[0]",
            }
        ),
        encoding="utf-8",
    )
    trial = {
        "candidate_id": "winner-1",
        "params": anchors["winner"]["expected"]["params"],
        "error": None,
        "slo_violated": False,
        "performance": {"generate_speed": 120},
    }
    path = run / "results.round-1.json"
    path.write_text(json.dumps({"trials": [trial]}), encoding="utf-8")
    proposal = build_proposal(brief, tmp_path, run)
    assert proposal["internal_validation"]["observed"]["independent_verification"] == "incomplete"
    assert proposal["expected_effect"]["delta_pct"] == 0
    assert "待 Tuner" in proposal["expected_effect"]["conditions"]
    assert any(ref.replace("\\", "/").endswith("/baseline.json") for ref in proposal["artifacts"])
    trial["slo_violated"] = True
    path.write_text(json.dumps({"trials": [trial]}), encoding="utf-8")
    with pytest.raises(ValueError, match="SLO-compliant"):
        build_proposal(brief, tmp_path, run)
    trial["slo_violated"] = False
    path.write_text(json.dumps({"trials": [trial]}), encoding="utf-8")
    anchors["winner"]["launch_plan"]["cleanup_confirmed"] = False
    with pytest.raises(ValueError, match="cleaned"):
        build_proposal(brief, tmp_path, run)
