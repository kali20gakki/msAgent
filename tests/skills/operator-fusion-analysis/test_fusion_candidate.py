import copy
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

ROOT = Path(__file__).parents[3]
SKILL = ROOT / "src/domain_agents/common/skills/tuner/operator-fusion-analysis"
SCRIPT = SKILL / "scripts/fusion_candidate.py"
MODULE_SPEC = importlib.util.spec_from_file_location("fusion_candidate", SCRIPT)
MODULE = importlib.util.module_from_spec(MODULE_SPEC)
MODULE_SPEC.loader.exec_module(MODULE)
analyze = MODULE.analyze


@pytest.fixture
def chain():
    return json.loads((SKILL / "assets/chain.example.json").read_text(encoding="utf-8"))


def test_complete_chain_estimates_and_schema(chain):
    Draft202012Validator(
        json.loads((SKILL / "assets/chain.schema.json").read_text())
    ).validate(chain)
    result = analyze(chain)
    assert result["decision"] == "high-priority"
    assert result["feasibility"] == "verified"
    assert result["estimated_intermediate_gm_bytes"] == 4 * 1024 * 1024
    assert result["benefits"]["launch_saving_us_per_call"] == pytest.approx(4.9)
    assert result["benefits"]["gm_transfer_saving_us_per_call"] == pytest.approx(
        5.24288
    )
    assert result["benefits"]["ranking_proxy_us_per_step"] == pytest.approx(4.9 * 32)
    assert result["chain"] == ["rms_norm", "rope", "quant"]
    assert result["context"] == chain["context"]
    assert result["verification"] == chain["verification"]
    assert result["resource_budgets"][0]["buffer_bytes"] == 40960


@pytest.mark.parametrize("count", [2, 7, 100])
def test_names_alone_do_not_prove_fusibility(count):
    result = analyze({"operators": [{"name": f"op{i}"} for i in range(count)]})
    assert result["decision"] == "needs-evidence"
    assert result["score"] is None
    assert result["baseline_launch_us"] is None
    assert result["benefits"]["ranking_proxy_us_per_step"] is None


@pytest.mark.parametrize("method", ["device_duration", "kernel_duration", "kernel_details.csv", "device_event"])
def test_device_duration_cannot_supply_host_dispatch(chain, method):
    chain["provenance"]["operators.rms_norm.launch_us"]["method"] = method
    with pytest.raises(ValueError, match="device duration is not Host dispatch"):
        analyze(chain)


def test_unmeasured_accuracy_is_not_failed_accuracy(chain):
    del chain["baseline"]["accuracy_checked"]
    result = analyze(chain)
    assert result["decision"] != "reject"
    assert "unfused baseline accuracy failed" not in result["reasons"]
    assert result["score"] is None


@pytest.mark.parametrize(
    "change",
    [
        {"external_consumers": ["outside"]},
        {"is_graph_output": True},
        {"preserve_write": True},
    ],
)
def test_required_materialization_keeps_write(chain, change):
    chain["intermediates"][0].update(change)
    result = analyze(chain)
    assert result["tensor_savings"][0]["eliminable_writes"] == 0
    assert result["tensor_savings"][0]["eliminable_reads"] == 1
    assert result["estimated_intermediate_gm_bytes"] == 3 * 1024 * 1024


def test_multiple_consumers_count_distinct_reads(chain):
    chain["intermediates"][0]["consumers"] = ["rope", "quant"]
    assert analyze(chain)["tensor_savings"][0]["saved_bytes"] == 3 * 1024 * 1024


def test_partial_legacy_tensor_does_not_claim_savings(chain):
    chain["intermediates"] = [{"after": "rms_norm", "bytes": 1024}]
    result = analyze(chain)
    assert result["decision"] == "needs-evidence"
    assert result["estimated_intermediate_gm_bytes"] == 0
    assert result["score"] is None


@pytest.mark.parametrize(
    "field",
    ["dependencies_verified", "side_effects_safe", "same_stream", "on_chip_feasible"],
)
def test_unsafe_and_unknown_constraints_are_separate(chain, field):
    chain["verification"][field] = False
    assert analyze(chain)["decision"] == "reject"
    del chain["verification"][field]
    assert analyze(chain)["decision"] == "needs-evidence"


def test_baseline_missing_failed_and_passed_are_distinct(chain):
    del chain["baseline"]
    assert analyze(chain)["decision"] == "measure-first"
    chain["baseline"] = {"accuracy_checked": False, "kernel_us": 8.1}
    result = analyze(chain)
    assert result["decision"] == "reject"
    assert result["score"] is None


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("operators", "launch_us", -1),
        ("operators", "launch_us", float("nan")),
        ("operators", "launch_us", float("inf")),
        ("operators", "launch_us", True),
        ("operators", "launch_us", "3"),
        ("intermediates", "bytes", -1024),
        ("intermediates", "bytes", 0.5),
        ("intermediates", "is_graph_output", "false"),
        ("intermediates", "after", "not_in_chain"),
        ("intermediates", "after", None),
        ("intermediates", "consumers", ["rms_norm"]),
        ("intermediates", "consumers", ["outside"]),
        ("intermediates", "external_consumers", ["rope"]),
        ("intermediates", "consumers", ["rope", "rope"]),
        ("estimate", "effective_gm_bandwidth_gbps", 0),
        ("context", "calls_per_step", -1),
        ("context", "calls_per_step", 0.5),
        ("verification", "same_stream", 1),
        ("baseline", "accuracy_checked", "true"),
    ],
)
def test_rejects_invalid_values_and_references(chain, section, key, value):
    target = chain[section][0] if isinstance(chain[section], list) else chain[section]
    target[key] = value
    with pytest.raises(ValueError):
        analyze(chain)


@pytest.mark.parametrize("section", ["operators", "intermediates"])
def test_duplicate_ids_rejected(chain, section):
    chain[section].append(copy.deepcopy(chain[section][0]))
    with pytest.raises(ValueError, match="duplicate"):
        analyze(chain)


def test_unknown_field_rejected(chain):
    chain["verification"]["dependences_verified"] = True
    with pytest.raises(ValueError, match="unknown fields"):
        analyze(chain)


def test_frequency_affects_bounded_score_and_zero_is_known(chain):
    chain["context"]["calls_per_step"] = 1
    once = analyze(chain)
    chain["context"]["calls_per_step"] = 1000
    frequent = analyze(chain)
    assert 0 <= once["score"] < frequent["score"] <= 100
    chain["context"]["calls_per_step"] = 0
    assert analyze(chain)["score"] == 0
    del chain["context"]["calls_per_step"]
    assert analyze(chain)["score"] is None


def test_additional_cost_visible_and_device_saving_capped(chain):
    chain["estimate"]["effective_gm_bandwidth_gbps"] = 1
    chain["estimate"]["extra_device_us"] = 10
    result = analyze(chain)
    assert result["decision"] == "measure-first"
    assert result["risks"]
    assert result["benefits"]["net_device_saving_us_per_call"] == pytest.approx(-1.9)
    assert result["benefits"]["ranking_proxy_us_per_step"] == pytest.approx(4.9 * 32)


def test_kind_and_chain_length_do_not_add_bonus(chain):
    before = analyze(chain)["score"]
    chain["operators"][0]["kind"] = "cache"
    chain["operators"][1]["kind"] = "quant"
    chain["operators"].append({"name": "extra", "launch_us": 0})
    chain["provenance"]["operators.extra.launch_us"] = copy.deepcopy(
        chain["provenance"]["operators.quant.launch_us"]
    )
    assert analyze(chain)["score"] == before


def test_cli_valid_and_invalid_inputs(chain, tmp_path):
    evidence = tmp_path / "example-only"
    evidence.mkdir()
    for name in ["baseline.json", "source-and-tiling-review.md", "cost-model.md"]:
        (evidence / name).write_text("test fixture evidence", encoding="utf-8")
    source = tmp_path / "chain.json"
    output = tmp_path / "result.json"
    source.write_text(json.dumps(chain), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(source), "--output", str(output)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(output.read_text())["decision"] == "high-priority"
    assert (
        json.loads(output.read_text())["evidence_files"][
            str(evidence / "baseline.json")
        ]
        == hashlib.sha256(b"test fixture evidence").hexdigest()
    )
    source.write_text('{"operators": null}', encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(source)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "operators must be a list" in result.stderr
    assert "Traceback" not in result.stderr


def test_single_operator_rejected():
    assert analyze({"operators": [{"name": "add"}]})["decision"] == "reject"


def test_partial_timing_and_independent_operations(chain):
    chain["intermediates"] = []
    assert analyze(chain)["estimated_intermediate_gm_bytes"] == 0
    del chain["operators"][0]["launch_us"]
    result = analyze(chain)
    assert result["decision"] == "measure-first"
    assert result["baseline_launch_us"] is None
    assert result["score"] is None


def test_disjoint_packed_slices_match_traffic_difference():
    spec = {
        "operators": [{"name": name} for name in ["pack", "norm_q", "norm_k"]],
        "intermediates": [
            {
                "id": name,
                "after": "pack",
                "bytes": size,
                "consumers": consumers,
                "external_consumers": external,
                "is_graph_output": False,
                "preserve_write": bool(external),
            }
            for name, size, consumers, external in [
                ("q_region", 2048, ["norm_q"], []),
                ("k_region", 2048, ["norm_k"], []),
                ("v_region", 6144, [], ["recurrent"]),
            ]
        ],
    }
    result = analyze(spec)
    original_read_write = 2 * (10240 + 2048 + 2048)
    fused_read_write = 2 * 10240
    assert (
        result["estimated_intermediate_gm_bytes"]
        == original_read_write - fused_read_write
        == 8192
    )
    assert [item["saved_bytes"] for item in result["tensor_savings"]] == [4096, 4096, 0]


def test_host_regression_requires_measurement(chain):
    chain["estimate"]["fused_launch_us"] = 100
    result = analyze(chain)
    assert result["decision"] == "measure-first"
    assert result["risks"]
    assert result["benefits"]["launch_saving_us_per_call"] == pytest.approx(-91.9)
    assert result["benefits"]["ranking_proxy_us_per_step"] == pytest.approx(
        result["benefits"]["net_device_saving_us_per_call"]
        * chain["context"]["calls_per_step"]
    )


@pytest.mark.parametrize(
    "spec",
    [
        None,
        [],
        {"operators": {}},
        {"intermediates": {}},
        {"context": []},
        {"schema_version": True},
        {"operators": [{"name": " "}]},
    ],
)
def test_malformed_structures(spec):
    with pytest.raises(ValueError):
        analyze(spec)


def test_verification_requires_evidence_refs(chain):
    del chain["verification"]["evidence_refs"]
    result = analyze(chain)
    assert result["decision"] == "needs-evidence"
    assert result["score"] is None


def test_partial_schema_and_runtime_agree():
    partial = {
        "operators": [{"name": "add"}, {"name": "mul"}],
        "intermediates": [{"bytes": 1024}],
    }
    schema = json.loads((SKILL / "assets/chain.schema.json").read_text())
    Draft202012Validator(schema).validate(partial)
    assert analyze(partial)["decision"] == "needs-evidence"


def test_cli_missing_file_and_invalid_json(tmp_path):
    source = tmp_path / "input.json"
    for content in [None, "{broken"]:
        if content is not None:
            source.write_text(content, encoding="utf-8")
        result = subprocess.run(
            [sys.executable, str(SCRIPT), str(source)],
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 2
        assert "Traceback" not in result.stderr


def test_unsupported_timings_do_not_produce_scores(chain):
    del chain["provenance"]
    result = analyze(chain)
    assert result["decision"] == "measure-first"
    assert result["score"] is None
    assert all(value is None for value in result["benefits"].values())
    assert result["estimated_intermediate_gm_bytes"] == 4 * 1024 * 1024


@pytest.mark.parametrize(
    "kind,match", [("historical", True), ("measured", False), ("estimated", True)]
)
def test_baseline_identity_and_measurement_required(chain, kind, match):
    chain["provenance"]["baseline.kernel_us"].update(
        kind=kind, implementation_match=match
    )
    result = analyze(chain)
    assert result["score"] is None
    assert result["benefits"]["net_device_saving_us_per_call"] is None
    assert result["decision"] == "measure-first"


def test_net_speedup_does_not_prove_zero_extra_cost(chain):
    chain["estimate"]["extra_device_us"] = 0
    chain["provenance"]["estimate.extra_device_us"]["method"] = "fused_total_is_faster"
    result = analyze(chain)
    assert result["benefits"]["net_device_saving_us_per_call"] is None
    assert result["score"] is None
    chain["provenance"]["estimate.extra_device_us"]["method"] = "isolated_measurement"
    assert analyze(chain)["benefits"]["net_device_saving_us_per_call"] == pytest.approx(
        5.24288
    )


@pytest.mark.parametrize(
    "change",
    [
        {"kind": "guess"},
        {"kind": []},
        {"implementation_match": "true"},
        {"evidence_ref": ""},
        {"typo": 1},
    ],
)
def test_invalid_provenance_rejected(chain, change):
    chain["provenance"]["baseline.kernel_us"].update(change)
    schema = json.loads((SKILL / "assets/chain.schema.json").read_text())
    assert list(Draft202012Validator(schema).iter_errors(chain))
    with pytest.raises(ValueError):
        analyze(chain)


def test_cli_requires_existing_evidence_before_output(chain, tmp_path):
    source = tmp_path / "chain.json"
    output = tmp_path / "result.json"
    source.write_text(json.dumps(chain), encoding="utf-8")
    command = [sys.executable, str(SCRIPT), str(source), "--output", str(output)]
    for content in [None, ""]:
        evidence = tmp_path / "example-only/source-and-tiling-review.md"
        evidence.parent.mkdir(exist_ok=True)
        if content is not None:
            evidence.write_text(content)
        result = subprocess.run(command, check=False, capture_output=True, text=True)
        assert result.returncode == 2
        assert "evidence file missing or empty before evaluation" in result.stderr
        assert not output.exists()


def test_cli_explicit_evidence_root_and_anchor(chain, tmp_path):
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    (evidence / "review.md").write_text("fixture", encoding="utf-8")
    chain["verification"]["evidence_refs"] = ["review.md#dependencies"]
    chain["baseline"]["evidence_ref"] = "review.md#baseline"
    for record in chain["provenance"].values():
        record["evidence_ref"] = "review.md"
    for record in chain["outputs"] + chain["resources"]:
        record["evidence_ref"] = "review.md"
    source = tmp_path / "chain.json"
    source.write_text(json.dumps(chain), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(source), "--evidence-root", str(evidence)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert len(json.loads(result.stdout)["evidence_files"]) == 1


def test_external_output_must_be_preserved(chain):
    chain["outputs"][0]["materialized"] = False
    result = analyze(chain)
    assert result["decision"] == "reject"
    assert result["score"] is None
    assert any("external output" in reason for reason in result["reasons"])


def test_existing_api_resources_need_runtime_evidence_without_guessed_capacity(chain):
    chain["resources"] = [{
        "id": "backend",
        "kind": "existing_api",
        "api": "target_backend.operation",
        "evidence_ref": "api-contract.md",
    }]
    result = analyze(chain)
    assert result["decision"] == "needs-evidence"
    chain["resources"][0]["validation_ref"] = "target-graph-run.json"
    assert analyze(chain)["decision"] != "needs-evidence"
    chain["resources"][0]["capacity_bytes"] = 1024
    with pytest.raises(ValueError, match="tile budget fields"):
        analyze(chain)


@pytest.mark.parametrize("field", ["outputs", "resources"])
def test_flags_alone_do_not_prove_boundary_or_resources(chain, field):
    del chain[field]
    result = analyze(chain)
    assert result["decision"] == "needs-evidence"
    assert result["feasibility"] == "unknown"
    assert result["score"] is None


def test_double_buffer_reserve_and_capacity_boundary(chain):
    resource = chain["resources"][0]
    resource["capacity_bytes"] = 40960 + 32768
    assert analyze(chain)["resource_budgets"][0]["fits"] is True
    resource["capacity_bytes"] -= 1
    result = analyze(chain)
    assert result["decision"] == "reject"
    assert result["resource_budgets"][0]["fits"] is False
    assert any("exceed capacity" in reason for reason in result["reasons"])


@pytest.mark.parametrize(
    "field", ["capacity_bytes", "reserve_bytes", "buffers", "evidence_ref"]
)
def test_incomplete_budget_not_verified(chain, field):
    del chain["resources"][0][field]
    result = analyze(chain)
    assert result["decision"] == "needs-evidence"


def test_incomplete_buffer_does_not_report_fitting_budget(chain):
    del chain["resources"][0]["buffers"][0]["bytes"]
    result = analyze(chain)
    assert result["decision"] == "needs-evidence"
    assert result["resource_budgets"] == []


@pytest.mark.parametrize(
    "change",
    [{"bytes": -1}, {"bytes": True}, {"copies": 0}, {"copies": 1.5}, {"unknown": 3}],
)
def test_invalid_buffer_budget_rejected(chain, change):
    chain["resources"][0]["buffers"][0].update(change)
    with pytest.raises(ValueError):
        analyze(chain)


def test_cli_checks_output_and_resource_evidence(chain, tmp_path):
    for ref in [
        "example-only/source-and-tiling-review.md",
        "example-only/baseline.json",
        "example-only/cost-model.md",
    ]:
        path = tmp_path / ref
        path.parent.mkdir(exist_ok=True)
        path.write_text("fixture")
    chain["resources"][0]["evidence_ref"] = "missing-capacity-review.md"
    with pytest.raises(ValueError, match="missing-capacity-review"):
        MODULE.check_evidence_files(chain, tmp_path)
