"""Self-contained unittest coverage for the published v1.2 domain contract."""

import copy
import os
from pathlib import Path
import subprocess
import sys
import unittest

from domain_agents.kernel.contracts import ContractError
from domain_agents.kernel import domain_contract
from domain_agents.kernel.domain_contract import (
    validate_brief,
    validate_proposal,
    validate_result,
)


def brief():
    """Build a fresh contract example without external files or fixtures."""
    return {
        "schema_version": "1.4", "brief_id": "brief-kernel-c0-r1",
        "run_id": "run-001", "domain": "kernel",
        "cycle": {"macro_cycle": 0, "round": 1},
        "caller": "spine:tuner_orchestrator@36d6a2d",
        "identity": {
            "model": {"name": "model", "path": "/models/model"},
            "framework": {"name": "vllm-ascend", "versions": {
                "vllm": "0.10", "vllm_ascend": "0.10", "torch_npu": "2.7", "cann": "8.3",
            }},
            "hardware": {"topology": "single_node", "nodes": [{
                "host": "host-a", "role": "head", "npu": "Ascend910B", "cards": [0, 1],
            }]},
        },
        "objective": {
            "user_goal": {"declared": False}, "maximize": "throughput_qps",
            "constraints": {"golden_pass_required": True,
                            "no_regression_axes": ["ttft"], "forbidden_changes": ["tp_degree"],
                            "latency_slo": {"ttft": 2500.0}},
        },
        "workload": {"isl": 128, "osl": 128, "conc": 1},
        "baseline_reference": {
            "effective_config": {"serving_flags": {}, "env": {},
                                 "launch_recipe": "/run/resolved.json", "code_edits": []},
            "metrics": {"throughput_qps": 10.0}, "noise_band_pct": 1.0,
            "artifacts_dir": "/run/baseline",
            "launch": {"argv": ["vllm", "serve", "/models/model"], "env": {},
                       "recipe_ref": "/run/resolved.json", "multi_node": None},
        },
        "measurement_protocol": {
            "scoring": "same-window same-machine pair, median of 3",
            "warmup_runs": 1, "measure_runs": 3, "golden_check": True,
            "bench_protocol": {"tool": "aisbench"},
        },
        "resource_grant": None, "shared_evidence": {"prior_artifacts": []},
        "process": {"workspace_dir": "/run/domains/kernel/c0-r1",
                    "result_path": "/run/domains/kernel/c0-r1/result.json",
                    "read_only_paths": ["/run/resolved.json"],
                    "deadline_wall_clock_s": 60, "budget": {"max_turns": 10},
                    "time_budget": {"total_s": 7200.0, "elapsed_s": 600.0,
                                    "remaining_disposable_s": 6000.0}},
    }


def grant():
    return {"nodes": [{"host": "host-a", "cards": [0]}],
            "service_ports": {"host-a": [8000]}, "lease_window_s": 60,
            "ownership": "exclusive", "release_terms": "release on return",
            "self_test": "claims only; spine owns final measurement"}


def result():
    return {
        "schema_version": "1.3", "brief_id": "brief-kernel-c0-r1", "status": "completed",
        "identity_echo": {"model_name": "model", "framework_name": "vllm-ascend",
                          "framework_version": "0.10", "nodes": [{"host": "host-a", "cards": [0, 1]}]},
        "proposals": ["proposals/prop-001.json"],
        "claimed_summary": {"best_proposal_id": None, "claimed_e2e_delta_pct": None,
                            "claimed_vs": None, "best_round": None},
        "provenance": {"agent": {"name": "kernel-agent", "version": "0.1", "runtime": "stdlib"},
                       "timing": {"started": "2026-11-12T09:00:00Z", "ended": "2026-11-12T09:00:01Z",
                                  "wall_clock_s": 1, "turns_used": 1}, "budget_exhausted": False},
    }


def proposal():
    return {
        "id": "prop-001", "priority": 1, "title": "Kernel change", "kind": "files",
        "change": {"serving_flags": {}, "env": {}, "files": [
            {"path": "source/kernel.py", "sha256": "a" * 64, "content": ""},
        ]},
        "rationale": "Reduce overhead", "evidence_refs": [],
        "expected_effect": {"metric": "throughput_qps", "delta_pct": 3.0,
                            "confidence": "medium", "conditions": ""},
        "internal_validation": {"self_tested": False, "protocol": None, "observed": None},
        "reversible": True, "artifacts": [],
    }


def at(data, path):
    for key in path:
        data = data[key]
    return data


class DomainContractTests(unittest.TestCase):
    def reject_values(self, factory, validator, path, values):
        for value in values:
            with self.subTest(path=path, value=repr(value)):
                data = factory()
                at(data, path[:-1])[path[-1]] = value
                with self.assertRaises(ContractError):
                    validator(data)

    def require_keys(self, factory, validator, path, keys):
        for key in keys.split():
            with self.subTest(path=path, missing=key):
                data = factory()
                del at(data, path)[key]
                with self.assertRaises(ContractError):
                    validator(data)

    def test_valid_documents_return_none_and_do_not_mutate(self):
        for factory, validator in ((brief, validate_brief), (result, validate_result), (proposal, validate_proposal)):
            data = factory()
            before = copy.deepcopy(data)
            self.assertIsNone(validator(data))
            self.assertEqual(data, before)
        self.assertIs(domain_contract.ContractError, ContractError)

    def test_invalid_roots_and_json_values_use_contract_error(self):
        for validator in (validate_brief, validate_result, validate_proposal):
            for value in (None, [], "", 1, True, {1: "non-string key"}, {"bad": object()}):
                with self.subTest(validator=validator.__name__, value=repr(value)):
                    with self.assertRaises(ContractError):
                        validator(value)
        data = proposal()
        data["change"]["env"]["cycle"] = data
        with self.assertRaises(ContractError):
            validate_proposal(data)

    def test_brief_has_exactly_fourteen_required_top_level_keys(self):
        self.assertEqual(len(brief()), 14)
        self.require_keys(brief, validate_brief, (), " ".join(brief()))

    def test_entry_is_optional_with_closed_vocabulary(self):
        for value in ("first", "reloop"):
            data = brief()
            data["entry"] = value
            self.assertIsNone(validate_brief(data))
        self.reject_values(brief, validate_brief, ("entry",), ["third", "", None, [], 1])

    def test_explicit_local_routing_does_not_impersonate_active_slot(self):
        self.reject_values(brief, validate_brief, ("domain",), ["serving", "quant", "", None, []])
        legacy = brief()
        legacy["slot"] = "KERNEL"
        with self.assertRaises(ContractError):
            validate_brief(legacy)
        data = brief()
        data["domain"] = "serving"
        self.assertIsNone(validate_brief(data, expected_domain="serving"))
        data["domain"] = "future"
        self.assertIsNone(validate_brief(data, expected_domain="future"))
        with self.assertRaises(ContractError):
            validate_brief(brief(), expected_domain=None)

    def test_brief_required_nested_fields(self):
        groups = [
            (("cycle",), "macro_cycle round"),
            (("identity",), "model framework hardware"),
            (("identity", "model"), "name path"),
            (("identity", "framework"), "name versions"),
            (("identity", "framework", "versions"), "vllm vllm_ascend torch_npu cann"),
            (("identity", "hardware"), "topology nodes"),
            (("identity", "hardware", "nodes", 0), "host role npu cards"),
            (("objective",), "user_goal maximize constraints"),
            (("objective", "user_goal"), "declared"),
            (("objective", "constraints"),
             "golden_pass_required no_regression_axes forbidden_changes latency_slo"),
            (("workload",), "isl osl conc"),
            (("baseline_reference",), "effective_config metrics noise_band_pct artifacts_dir launch"),
            (("baseline_reference", "effective_config"), "serving_flags env launch_recipe code_edits"),
            (("baseline_reference", "launch"), "argv env recipe_ref"),
            (("measurement_protocol",), "scoring warmup_runs measure_runs golden_check bench_protocol"),
            (("shared_evidence",), "prior_artifacts"),
            (("process",), "workspace_dir result_path read_only_paths budget"),
            (("process", "budget"), "max_turns"),
        ]
        for path, keys in groups:
            self.require_keys(brief, validate_brief, path, keys)

    def test_measurement_protocol_rejects_retired_judge(self):
        data = brief()
        data["measurement_protocol"]["judge"] = {"metric": "throughput_qps", "op": ">", "value": 10}
        with self.assertRaisesRegex(ContractError, "unknown keys.*judge"):
            validate_brief(data)

    def test_structural_objects_are_closed_everywhere(self):
        documents = [(brief, validate_brief, [(), ("cycle",), ("identity",), ("identity", "model"),
            ("identity", "framework"), ("identity", "framework", "versions"), ("identity", "hardware"),
            ("identity", "hardware", "nodes", 0), ("objective",), ("objective", "user_goal"),
            ("objective", "constraints"), ("workload",), ("baseline_reference",),
            ("baseline_reference", "effective_config"), ("baseline_reference", "launch"),
            ("measurement_protocol",), ("shared_evidence",),
            ("process",), ("process", "budget")]),
            (result, validate_result, [(), ("identity_echo",), ("identity_echo", "nodes", 0),
                ("claimed_summary",), ("provenance",), ("provenance", "agent"), ("provenance", "timing")]),
            (proposal, validate_proposal, [(), ("change",), ("change", "files", 0),
                ("expected_effect",), ("internal_validation",)])]
        for factory, validator, paths in documents:
            for path in paths:
                with self.subTest(document=validator.__name__, path=path):
                    data = factory()
                    at(data, path)["unpublished"] = None
                    with self.assertRaisesRegex(ContractError, "unknown keys"):
                        validator(data)

    def test_optional_brief_groups_and_upstream_open_strings(self):
        data = brief()
        data["identity"]["model"].update(dtype="bfloat16", quantization=None, parallelism={"tp": 0, "ep": 1, "pp": 2})
        data["identity"]["framework"]["name"] = "future-framework"
        hardware = data["identity"]["hardware"]
        hardware["topology"] = "cluster"
        hardware["interconnect"] = {"type": "hccs", "hccl": None}
        hardware["nodes"][0].update(memory_gb_per_card=64.0, container={"image": "image", "name": "worker"})
        data["objective"]["user_goal"] = {"declared": True, "metric": "future_axis", "op": "future_op", "value": 0}
        data["workload"].update(dataset_ref="/data", anchor_point="host-a:cards-0-1")
        data["baseline_reference"]["launch"]["multi_node"] = {"mechanism": "ray", "workers": ["host-b"]}
        data["measurement_protocol"]["note"] = "note"
        data["process"].update(scratch_dir="/scratch", evidence_dir="/evidence", prior_state=None)
        self.assertIsNone(validate_brief(data))
        for path in (("identity", "model", "parallelism"), ("identity", "hardware", "interconnect"),
                     ("identity", "hardware", "nodes", 0, "container"), ("baseline_reference", "launch", "multi_node")):
            changed = copy.deepcopy(data)
            at(changed, path)["unpublished"] = "x"
            with self.subTest(path=path), self.assertRaises(ContractError):
                validate_brief(changed)
        for key in ("metric", "op", "value"):
            changed = copy.deepcopy(data)
            del changed["objective"]["user_goal"][key]
            with self.subTest(missing=key), self.assertRaises(ContractError):
                validate_brief(changed)

    def test_brief_optional_fields_are_not_untyped_or_nullable_by_accident(self):
        for path in (("identity", "model", "dtype"), ("workload", "anchor_point"), ("workload", "dataset_ref"),
                     ("process", "scratch_dir"), ("process", "evidence_dir"), ("measurement_protocol", "note")):
            self.reject_values(brief, validate_brief, path, [None, "", "  ", 1, False, []])
        for path in (("identity", "model", "quantization"), ("process", "prior_state")):
            self.reject_values(brief, validate_brief, path, ["", False, [], {}])
        data = brief()
        data["objective"]["user_goal"]["value"] = True
        with self.assertRaises(ContractError):
            validate_brief(data)

    def test_brief_integer_boundaries_and_bool_rejection(self):
        zero_paths = [("cycle", "macro_cycle"), ("workload", "isl"), ("workload", "osl"),
                      ("workload", "conc"), ("measurement_protocol", "warmup_runs"),
                      ("identity", "hardware", "nodes", 0, "cards", 0)]
        positive_paths = [("cycle", "round"), ("measurement_protocol", "measure_runs")]
        for path in zero_paths + positive_paths:
            self.reject_values(brief, validate_brief, path, [True, False, 1.0, -1, None, "1", float("nan")])
            data = brief()
            at(data, path[:-1])[path[-1]] = 0 if path in zero_paths else 1
            self.assertIsNone(validate_brief(data))
        for path in positive_paths:
            self.reject_values(brief, validate_brief, path, [0])
        # 租约/墙钟/SDK 轮次上限是「正整数或 null」面：None＝不设上限（显式合法），
        # 其它非整数形态照拒
        for path in (("resource_grant", "lease_window_s"),
                     ("process", "deadline_wall_clock_s"),
                     ("process", "budget", "max_turns")):
            data = brief()
            data["resource_grant"] = grant()
            at(data, path[:-1])[path[-1]] = None
            self.assertIsNone(validate_brief(data))
            for bad in (0, -1, True, 1.0, "1", float("nan")):
                with self.subTest(path=path, bad=repr(bad)):
                    data = brief()
                    data["resource_grant"] = grant()
                    at(data, path[:-1])[path[-1]] = bad
                    with self.assertRaises(ContractError):
                        validate_brief(data)

    def test_leased_grant_shape_not_kernel_bundle_policy(self):
        def leased():
            data = brief()
            data["resource_grant"] = grant()
            return data
        self.assertIsNone(validate_brief(leased()))
        self.require_keys(leased, validate_brief, ("resource_grant",), " ".join(k for k in grant() if k != "lease_window_s"))
        self.require_keys(leased, validate_brief, ("resource_grant", "nodes", 0), "host cards")
        for path in (("resource_grant",), ("resource_grant", "nodes", 0)):
            data = leased()
            at(data, path)["unpublished"] = 1
            with self.assertRaises(ContractError):
                validate_brief(data)
        self.reject_values(leased, validate_brief, ("resource_grant", "lease_window_s"), [0, -1, True, 1.0])
        self.reject_values(leased, validate_brief, ("resource_grant", "service_ports"), [{}, {"host-a": []}, {"host-a": [True]}, {"host-a": [-1]}])
        data = leased()
        # This layer has no local single-host/card-count or lease/result bundle rule.
        data["resource_grant"]["nodes"].append({"host": "host-b", "cards": [2, 3, 4]})
        data["resource_grant"]["service_ports"]["host-b"] = [0, 8001]
        self.assertIsNone(validate_brief(data))

    def test_required_nonempty_collections_and_string_arrays(self):
        for path in (("identity", "hardware", "nodes"), ("identity", "hardware", "nodes", 0, "cards"),
                     ("baseline_reference", "launch", "argv")):
            self.reject_values(brief, validate_brief, path, [[], None, {}])
        # metrics 允许空表（上游未传基线时 domain 自测），但必须是对象
        self.reject_values(brief, validate_brief, ("baseline_reference", "metrics"), [[], None])
        data = brief()
        data["baseline_reference"]["metrics"] = {}
        self.assertIsNone(validate_brief(data))
        self.reject_values(brief, validate_brief, ("measurement_protocol", "bench_protocol"), [{}, [], None])
        for path in (("shared_evidence", "prior_artifacts"), ("process", "read_only_paths"),
                     ("objective", "constraints", "no_regression_axes"), ("objective", "constraints", "forbidden_changes")):
            self.reject_values(brief, validate_brief, path, [[None], [1], [False], [""]])

    def test_open_maps_allow_real_json_but_reject_nonfinite_nested_values(self):
        targets = [(brief, validate_brief, ("baseline_reference", "effective_config", "serving_flags")),
                   (brief, validate_brief, ("baseline_reference", "effective_config", "env")),
                   (brief, validate_brief, ("baseline_reference", "metrics")),
                   (brief, validate_brief, ("baseline_reference", "launch", "env")),
                   (brief, validate_brief, ("measurement_protocol", "bench_protocol")),
                   (proposal, validate_proposal, ("change", "env")),
                   (proposal, validate_proposal, ("internal_validation", "observed"))]
        for factory, validator, path in targets:
            data = factory()
            at(data, path[:-1])[path[-1]] = {"custom": [None, True, {"n": 1.5}]}
            self.assertIsNone(validator(data))
            for bad in (float("nan"), float("inf"), -float("inf"), object(), {1, 2}):
                with self.subTest(path=path, bad=repr(bad)):
                    at(data, path[:-1])[path[-1]] = {"custom": [{"nested": bad}]}
                    with self.assertRaises(ContractError):
                        validator(data)

    def test_result_required_fields(self):
        self.require_keys(result, validate_result, (), " ".join(result()))
        for path in (("identity_echo",), ("identity_echo", "nodes", 0), ("provenance",),
                     ("provenance", "agent"), ("provenance", "timing")):
            self.require_keys(result, validate_result, path, " ".join(at(result(), path)))

    def test_all_five_status_proposal_combinations(self):
        for status in ("completed", "partial", "exhausted", "failed", "needs_input"):
            for delivered in (False, True):
                with self.subTest(status=status, delivered=delivered):
                    data = result()
                    data["status"] = status
                    data["proposals"] = ["proposals/p.json"] if delivered else []
                    if delivered == (status in ("completed", "partial")):
                        self.assertIsNone(validate_result(data))
                    else:
                        with self.assertRaises(ContractError):
                            validate_result(data)
        self.reject_values(result, validate_result, ("status",), ["success", None, True, []])
        self.reject_values(result, validate_result, ("proposals",), [[{}], [None], ["  "], "p.json"])

    def test_result_optional_diagnostic_fields_follow_upstream(self):
        data = result()
        data.update(status_detail="", iteration_log=None, private_state=None)
        data["claimed_summary"] = {}
        self.assertIsNone(validate_result(data))
        data["claimed_summary"] = {"best_proposal_id": "not-cross-checked", "claimed_e2e_delta_pct": -2.5,
                                   "claimed_vs": "baseline", "best_round": 1}
        data["iteration_log"] = "iterations.jsonl"
        self.assertIsNone(validate_result(data))
        self.reject_values(result, validate_result, ("status_detail",), [None, True, {}])
        self.reject_values(result, validate_result, ("iteration_log",), ["", "  ", True, []])
        self.reject_values(result, validate_result, ("claimed_summary", "best_round"), [0, True, 1.0, -1])
        self.reject_values(result, validate_result, ("claimed_summary", "claimed_e2e_delta_pct"), [True, "1", float("inf")])

    def test_claimed_throughput_follows_upstream_claim_face(self):
        data = result()
        data["claimed_summary"]["claimed_throughput"] = {
            "throughput_qps": 2781.7738, "baseline_throughput_qps": 2730.5816,
            "measured_vs": "AISBench 3x median",
        }
        self.assertIsNone(validate_result(data))
        for key in ("throughput_qps", "baseline_throughput_qps"):
            for bad in (True, "1", -1, float("inf")):
                with self.subTest(key=key, bad=bad):
                    data = result()
                    data["claimed_summary"]["claimed_throughput"] = {key: bad}
                    with self.assertRaises(ContractError):
                        validate_result(data)
        for value in (True, 1.0, "x", [], {"unknown": 1}):
            with self.subTest(claimed_throughput=value):
                data = result()
                data["claimed_summary"]["claimed_throughput"] = value
                with self.assertRaises(ContractError):
                    validate_result(data)
    def test_claimed_throughput_is_accepted_and_type_checked(self):
        data = result()
        data["claimed_summary"]["claimed_throughput"] = {
            "throughput_qps": 861.1856,
            "baseline_throughput_qps": 830.9514,
            "measured_vs": "baseline measured_fresh median (output tokens/s)",
        }
        self.assertIsNone(validate_result(data))
        data["claimed_summary"]["claimed_throughput"] = {
            "throughput_qps": None, "baseline_throughput_qps": None, "measured_vs": None,
        }
        self.assertIsNone(validate_result(data))
        self.reject_values(result, validate_result, ("claimed_summary", "claimed_throughput"),
                           [True, 1, "x", []])

        def with_claimed_throughput():
            value = result()
            value["claimed_summary"]["claimed_throughput"] = {
                "throughput_qps": 861.1856, "baseline_throughput_qps": 830.9514,
                "measured_vs": "baseline measured_fresh median",
            }
            return value

        for key in ("throughput_qps", "baseline_throughput_qps"):
            self.reject_values(with_claimed_throughput, validate_result,
                               ("claimed_summary", "claimed_throughput", key),
                               [True, -1, "1", float("inf")])
        self.reject_values(with_claimed_throughput, validate_result,
                           ("claimed_summary", "claimed_throughput", "measured_vs"),
                           [True, "", []])
        data = with_claimed_throughput()
        data["claimed_summary"]["claimed_throughput"]["extra"] = 1
        with self.assertRaises(ContractError):
            validate_result(data)

    def test_private_state_cross_platform_path_safety_without_filesystem_io(self):
        data = result()
        for pointer in (None, "state.json", "state/nested.json", r"state\nested.json", "./state.json"):
            with self.subTest(pointer=pointer):
                data["private_state"] = pointer
                self.assertIsNone(validate_result(data))
        self.reject_values(result, validate_result, ("private_state",), [
            "", "  ", True, 1, {}, [], ".", "./", "/tmp/state", "\\state", "//host/share/state",
            r"\\host\share\state", "C:/state", r"C:\state", "C:state", r"\\?\C:\state",
            r"\\.\device", "../state", r"..\state", "dir/../../state", r"dir\..\state",
            "dir/..\\state", "dir\\../state", "dir/.. /state", r"dir\.. \state",
            "dir./state", "state:stream", "state\x00.json",
        ])

    def test_timing_are_nonnegative_integers_and_bools_are_not_integers(self):
        for key in ("wall_clock_s", "turns_used"):
            self.reject_values(result, validate_result, ("provenance", "timing", key),
                               [True, False, -1, 1.0, None, "1", float("inf")])
        data = result()
        data["provenance"]["timing"].update(wall_clock_s=0, turns_used=0)
        self.assertIsNone(validate_result(data))
        self.reject_values(result, validate_result, ("provenance", "budget_exhausted"), [0, 1, None, "true"])

    def test_proposal_required_fields_and_change_faces(self):
        self.require_keys(proposal, validate_proposal, (), " ".join(proposal()))
        self.require_keys(proposal, validate_proposal, ("change",), "serving_flags env files")
        self.require_keys(proposal, validate_proposal, ("change", "files", 0), "path sha256")
        self.require_keys(proposal, validate_proposal, ("expected_effect",), "metric delta_pct confidence conditions")
        self.require_keys(proposal, validate_proposal, ("internal_validation",), "self_tested")
        for kind in ("config_snapshot", "serving_flags", "env", "files"):
            with self.subTest(kind=kind):
                data = proposal()
                data["kind"] = kind
                data["change"] = {"serving_flags": {}, "env": {}, "files": []}
                with self.assertRaises(ContractError):
                    validate_proposal(data)
                face = "env" if kind == "config_snapshot" else kind
                data["change"][face] = proposal()["change"]["files"] if face == "files" else {"flag": "1"}
                self.assertIsNone(validate_proposal(data))
        self.reject_values(proposal, validate_proposal, ("kind",), ["patch", None, [], True])
        self.reject_values(proposal, validate_proposal, ("priority",), [0, -1, True, 1.0, "1"])
        self.reject_values(proposal, validate_proposal, ("reversible",), [0, 1, None])
        for face, bad in (("serving_flags", []), ("env", []), ("files", {})):
            self.reject_values(proposal, validate_proposal, ("change", face), [bad])

    def test_sha256_is_exact_lowercase_hex_and_content_is_optional(self):
        self.reject_values(proposal, validate_proposal, ("change", "files", 0, "sha256"),
                           ["a" * 63, "a" * 65, "A" * 64, "g" * 64, "a" * 64 + "\n", None, 1])
        data = proposal()
        del data["change"]["files"][0]["content"]
        self.assertIsNone(validate_proposal(data))
        self.reject_values(proposal, validate_proposal, ("change", "files", 0, "content"), [None, True, {}, 1])

    def test_internal_validation_conditional_requirements(self):
        data = proposal()
        data["internal_validation"] = {"self_tested": False}
        self.assertIsNone(validate_proposal(data))
        data["internal_validation"] = {"self_tested": True, "protocol": "aisbench", "observed": {"throughput_qps": 12}}
        self.assertIsNone(validate_proposal(data))
        for key in ("protocol", "observed"):
            for value in (None, [], True, False, float("nan"), float("inf")):
                changed = copy.deepcopy(data)
                changed["internal_validation"][key] = value
                with self.subTest(key=key, value=repr(value)), self.assertRaises(ContractError):
                    validate_proposal(changed)
            changed = copy.deepcopy(data)
            del changed["internal_validation"][key]
            with self.assertRaises(ContractError):
                validate_proposal(changed)
            for value in ("", 0, -1.5, {}):
                changed = copy.deepcopy(data)
                changed["internal_validation"][key] = value
                self.assertIsNone(validate_proposal(changed))
        self.reject_values(proposal, validate_proposal, ("internal_validation", "self_tested"), [0, 1, None])

    def test_nonfinite_numbers_and_boolean_numbers_are_rejected(self):
        for factory, validator, path in (
            (brief, validate_brief, ("baseline_reference", "noise_band_pct")),
            (brief, validate_brief, ("objective", "user_goal", "value")),
            (proposal, validate_proposal, ("expected_effect", "delta_pct")),
            (result, validate_result, ("claimed_summary", "claimed_e2e_delta_pct")),
        ):
            self.reject_values(factory, validator, path, [True, False, "3", float("nan"), float("inf"), -float("inf"), 10 ** 400])
        self.reject_values(proposal, validate_proposal, ("expected_effect", "confidence"), ["certain", [], None])
        for path in (("evidence_refs",), ("artifacts",)):
            self.reject_values(proposal, validate_proposal, path, [[None], [""], [1], {}])

    def test_only_stdlib_dependencies_no_tuner_import(self):
        source_root = str(Path(__file__).resolve().parents[3] / "src")
        code = (
            "import sys; sys.path.insert(0, " + repr(source_root) + "); "
            "from domain_agents.kernel.domain_contract import validate_brief, validate_result, validate_proposal; "
            "assert not any('tuner' in name for name in sys.modules)"
        )
        completed = subprocess.run([sys.executable, "-I", "-S", "-B", "-c", code],
                                   capture_output=True, text=True, env=dict(os.environ), timeout=30)
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)


if __name__ == "__main__":
    unittest.main()
