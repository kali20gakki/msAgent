import json
import pytest
from domain_agents.optix.delivery import build_proposal
from tuner.domains.result import validate_domain_proposal


def setup_case(tmp_path):
    trial = {"candidate_id": "r1-a", "error": None, "performance": {"throughput": 5.0}}
    (tmp_path / "best_result.json").write_text(json.dumps({**trial, "source_ref": "results.round-1.json#trials[0]"}))
    (tmp_path / "results.round-1.json").write_text(json.dumps({"round": 1, "trials": [trial]}))
    argv = ["vllm", "serve", "/model", "--port", "8004", "--tensor-parallel-size", "8", "--max-num-seqs", "8"]
    (tmp_path / "serve_command.json").write_text(json.dumps({"argv": argv}))
    return {
        "identity": {"model": {"path": "/model"}},
        "baseline_reference": {"launch": {"argv": argv, "env": {"ASCEND_RT_VISIBLE_DEVICES": "8,9"}}},
        "objective": {"maximize": "throughput_qps", "constraints": {"forbidden_changes": ["tp_degree"]}},
        "resource_grant": {"service_ports": {"node": [8004]}},
    }


def test_real_trial_to_valid_snapshot(tmp_path):
    b = setup_case(tmp_path)
    proposal = build_proposal(b, tmp_path)
    assert validate_domain_proposal(proposal, path="proposal.json") == []
    assert proposal["change"]["serving_flags"]["tensor-parallel-size"] == "8"
    assert proposal["internal_validation"]["observed"]["throughput"] == 5.0


def test_reject_unmeasured_or_changed_fixed_parameter(tmp_path):
    b = setup_case(tmp_path)
    path = tmp_path / "serve_command.json"
    doc = json.loads(path.read_text())
    doc["argv"][6] = "4"
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="forbidden"):
        build_proposal(b, tmp_path)
    setup_case(tmp_path)
    (tmp_path / "results.round-1.json").write_text(
        json.dumps({"trials": [{"candidate_id": "r1-a", "error": "failed"}]})
    )
    with pytest.raises(ValueError, match="successful measured"):
        build_proposal(b, tmp_path)


def test_delivery_keeps_observed_binding_for_final_bench_audit(tmp_path):
    brief = setup_case(tmp_path)
    launch = brief["baseline_reference"]["launch"]
    launch["env"]["HCCL_IF_IP"] = "192.0.2.1"
    command = {"argv": launch["argv"], "env": {"HCCL_IF_IP": "192.0.2.2"}}
    (tmp_path / "serve_command.json").write_text(json.dumps(command))
    assert build_proposal(brief, tmp_path)["change"]["env"]["HCCL_IF_IP"] == "192.0.2.2"
    assert launch["env"]["HCCL_IF_IP"] == "192.0.2.1"


def test_delivery_accepts_removed_unrestricted_flag(tmp_path):
    brief = setup_case(tmp_path)
    brief["baseline_reference"]["launch"]["argv"].append("--async-scheduling")
    proposal = build_proposal(brief, tmp_path)
    assert "async-scheduling" not in proposal["change"]["serving_flags"]


@pytest.mark.parametrize("ttft,tpot,selected", [(500, 50, True), (501, 50, False), (500, 51, False)])
def test_optix_limits_and_selection_receipt_without_input_judge(ttft, tpot, selected):
    from domain_agents.optix.recipe_export import build_selection_receipt
    from tuner.domains.brief import build_domain_brief
    from tuner.phases.handlers import _latency_slo_for
    from test_domain_brief_and_verify import _sources

    resolved = {"optix": {"ttft_limit_ms": 500, "tpot_limit_ms": 50}}
    slo = _latency_slo_for("hyperparam", resolved)
    brief = build_domain_brief(_sources(
        slot="hyperparam", latency_slo=slo, no_regression_axes=tuple(sorted(slo)),
        baseline_metrics={"throughput_qps": 100, "ttft_ms": 600, "tpot_ms": 60},
    ))
    assert "judge" not in brief["measurement_protocol"]
    observed = {"generate_speed": 120, "ttft_ms": ttft, "tpot_ms": tpot, "success_rate": 1}
    receipt = build_selection_receipt(
        brief, {"internal_validation": {"observed": observed}},
        proposal_ref="proposals/best.json", proposal_sha256="a" * 64,
    )
    assert receipt["checks"]["no_regression"] is True
    assert receipt["checks"]["latency_slo"] is selected
    assert receipt["selected"] is selected
    assert receipt["judge"]["value"] == 120


def test_delivery_cli_from_tuner_brief(tmp_path):
    from pathlib import Path
    from domain_agents.optix.delivery import main
    from tuner.domains.brief import build_domain_brief
    from test_domain_reference_plugin import _sources, RESOLVED_BOTH_AXES

    brief = build_domain_brief(_sources(tmp_path, RESOLVED_BOTH_AXES, slot="hyperparam"))
    workspace = Path(brief["process"]["workspace_dir"])
    run = workspace / "optix-run"
    run.mkdir(parents=True)
    brief_path = workspace / "handoff_brief.json"
    brief_path.write_text(json.dumps(brief), encoding="utf8")
    trial = {"candidate_id": "r1-a", "error": None, "performance": {"generate_speed": 100.0}}
    (run / "results.round-1.json").write_text(json.dumps({"trials": [trial]}))
    (run / "best_result.json").write_text(json.dumps({**trial, "source_ref": "results.round-1.json#trials[0]"}))
    (run / "serve_command.json").write_text(json.dumps({"argv": brief["baseline_reference"]["launch"]["argv"]}))
    assert main(["--brief", str(brief_path), "--run-dir", str(run)]) == 0
    proposal_path = workspace / "proposals" / "optix-best.json"
    proposal = json.loads(proposal_path.read_text(encoding="utf8"))
    assert validate_domain_proposal(proposal, path="proposal") == []
    receipt = json.loads((workspace / "evidence" / "workflow" / "decision.json").read_text(encoding="utf8"))
    assert receipt["schema"] == "hyperparam-decision/v1"
    assert receipt["proposal"] == "proposals/optix-best.json"
    import hashlib
    assert receipt["proposal_sha256"] == hashlib.sha256(proposal_path.read_bytes()).hexdigest()
    assert isinstance(receipt["selected"], bool) and receipt["directive"] in {"adopt_best", "reject"}
