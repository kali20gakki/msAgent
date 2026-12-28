"""Standalone v1.3 shape validators, aligned with upstream 36d6a2d + the
domain/slot field merge (routing key is ``domain``; ``slot`` is gone; the
optional ``entry`` key carries first|reloop invocation semantics).

Structural objects are closed; configuration/metric/protocol value maps are
open JSON objects. No I/O, tuner imports, identity comparison, artifact loading,
SHA content verification, or cross-document/leased bundle checks occur here.
``kernel`` is an explicit local routing default, not a claim that the current
orchestrator has registered that domain.
"""

from __future__ import annotations

import math
import re
from contextlib import contextmanager
from pathlib import PurePosixPath, PureWindowsPath

from .contracts import ContractError

__all__ = ["validate_brief", "validate_result", "validate_proposal"]


def _fail(path: str, message: str) -> None:
    raise ContractError(f"{path}: {message}")


def _json(value, path: str, ancestors: set[int]) -> None:
    """Reject non-JSON inputs and non-finite numbers even inside open maps."""
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float:
        if not math.isfinite(value):
            _fail(path, "expected finite number")
        return
    if type(value) not in (dict, list):
        _fail(path, "expected JSON value")
    if id(value) in ancestors:
        _fail(path, "cyclic JSON value")
    ancestors.add(id(value))
    try:
        if isinstance(value, dict):
            for key, item in value.items():
                if type(key) is not str:
                    _fail(path, "expected string object keys")
                _json(item, f"{path}.{key}", ancestors)
        else:
            for index, item in enumerate(value):
                _json(item, f"{path}[{index}]", ancestors)
    finally:
        ancestors.remove(id(value))


def _document(data, path: str) -> None:
    try:
        _json(data, path, set())
    except RecursionError as exc:
        raise ContractError(f"{path}: JSON nesting too deep") from exc


def _object(value, required: str, optional: str = "", *, path: str, warnings: list[str] | None = None) -> dict:
    if type(value) is not dict:
        _fail(path, "expected object")
    needed = set(required.split())
    allowed = needed | set(optional.split())
    missing = needed - value.keys()
    unknown = value.keys() - allowed
    if missing:
        _fail(path, f"missing required keys: {', '.join(sorted(missing))}")
    if unknown:
        message = f"unknown keys: {', '.join(sorted(unknown))}"
        if warnings is None:
            _fail(path, message)
        warnings.append(f"{path}: {message}")
    return value


def _str(value, path: str, *, empty: bool = False) -> None:
    if type(value) is not str or (not empty and not value.strip()):
        _fail(path, "expected string" if empty else "expected nonempty string")


def _int(value, path: str, low: int = 0) -> None:
    if type(value) is not int or value < low:
        _fail(path, f"expected integer >= {low} (not bool)")


def _optional_int(value, path: str, low: int = 0) -> None:
    """``None``＝显式「不设上限」（租约/墙钟），其余照整数门校验。"""
    if value is None:
        return
    _int(value, path, low)


def _num(value, path: str, low=None) -> None:
    if type(value) not in (int, float):
        _fail(path, "expected finite number (not bool)")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite or (low is not None and value < low):
        _fail(path, f"expected finite number" + (f" >= {low}" if low is not None else ""))


def _bool(value, path: str) -> None:
    if type(value) is not bool:
        _fail(path, "expected boolean")


def _list(value, path: str, *, nonempty: bool = False) -> list:
    if type(value) is not list or (nonempty and not value):
        _fail(path, "expected " + ("nonempty " if nonempty else "") + "list")
    return value


def _strings(value, path: str, *, nonempty: bool = False, empty: bool = False) -> None:
    for index, item in enumerate(_list(value, path, nonempty=nonempty)):
        _str(item, f"{path}[{index}]", empty=empty)


def _map(value, path: str, *, nonempty: bool = False) -> None:
    if type(value) is not dict or (nonempty and not value):
        _fail(path, "expected " + ("nonempty " if nonempty else "") + "object")


def _enum(value, choices: tuple, path: str) -> None:
    if type(value) is not str or value not in choices:
        _fail(path, f"expected one of {choices}")


def _optional_strings(data: dict, keys: str, path: str, *, nullable: bool = False) -> None:
    for key in keys.split():
        if key in data and not (nullable and data[key] is None):
            _str(data[key], f"{path}.{key}")


def _nodes(value, path: str, *, hardware: bool = False) -> None:
    for index, node in enumerate(_list(value, path, nonempty=True)):
        where = f"{path}[{index}]"
        _object(node, "host cards role npu" if hardware else "host cards",
                "memory_gb_per_card container" if hardware else "", path=where)
        _str(node["host"], where + ".host")
        for i, card in enumerate(_list(node["cards"], where + ".cards", nonempty=True)):
            _int(card, f"{where}.cards[{i}]")
        if hardware:
            for key in ("role", "npu"):
                _str(node[key], f"{where}.{key}")
            if "memory_gb_per_card" in node:
                _num(node["memory_gb_per_card"], where + ".memory_gb_per_card", 0)
            if node.get("container") is not None:
                container = _object(node["container"], "", "image name", path=where + ".container")
                _optional_strings(container, "image name", where + ".container")


def _validate_user_goal(value, path: str) -> None:
    _object(value, "declared", "metric op value", path=path)
    _bool(value["declared"], path + ".declared")
    if value["declared"]:
        _object(value, "declared metric op value", path=path)
    # Optional predicate fields still have types when declared=false.
    _optional_strings(value, "metric op", path)
    if "value" in value:
        _num(value["value"], path + ".value", 0)


@contextmanager
def _metadata(warnings):
    """Only the host records descriptive fields as warnings. Continue checking the grant."""
    try:
        yield
    except ContractError as exc:
        if warnings is None:
            raise
        warnings.append(str(exc))


def validate_brief(data: dict, *, expected_domain='kernel', warnings: list[str] | None = None) -> None:
    """Validate one brief; routing expectations are local, not a slot registry."""
    _document(data, "brief")
    _object(data, "schema_version brief_id run_id domain cycle caller identity objective "
            "workload baseline_reference measurement_protocol resource_grant shared_evidence process",
            "entry", path="brief", warnings=warnings)
    with _metadata(warnings):
        _enum(data["schema_version"], ("1.4", "1.5"), "schema_version")
    for key in ("brief_id", "run_id", "domain"):
        _str(data[key], key)
    with _metadata(warnings):
        _str(data["caller"], "caller")
    _str(expected_domain, "expected_domain")
    if data["domain"] != expected_domain:
        _fail("domain", f"expected {expected_domain} local routing")
    with _metadata(warnings):
        if "entry" in data:
            _enum(data["entry"], ("first", "reloop"), "entry")
    cycle = _object(data["cycle"], "macro_cycle round", path="cycle")
    _int(cycle["macro_cycle"], "cycle.macro_cycle")
    _int(cycle["round"], "cycle.round", 1)

    identity = _object(data["identity"], "model framework hardware", path="identity")
    model = _object(identity["model"], "name path", "dtype quantization parallelism", path="identity.model")
    _optional_strings(model, "name path dtype", "identity.model")
    _optional_strings(model, "quantization", "identity.model", nullable=True)
    if model.get("parallelism") is not None:
        parallel = _object(model["parallelism"], "", "tp ep pp", path="identity.model.parallelism")
        for key, value in parallel.items():
            _int(value, f"identity.model.parallelism.{key}")
    with _metadata(warnings):
        framework = _object(identity["framework"], "name versions", path="identity.framework")
        _str(framework["name"], "identity.framework.name")
        versions = _object(framework["versions"], "vllm vllm_ascend torch_npu cann", path="identity.framework.versions")
        _optional_strings(versions, "vllm vllm_ascend torch_npu cann", "identity.framework.versions")
    hardware = _object(identity["hardware"], "topology nodes", "interconnect", path="identity.hardware")
    # Upstream validates topology/framework/metric/op as strings, not new enums.
    _str(hardware["topology"], "identity.hardware.topology")
    _nodes(hardware["nodes"], "identity.hardware.nodes", hardware=True)
    if hardware.get("interconnect") is not None:
        interconnect = _object(hardware["interconnect"], "type", "hccl", path="identity.hardware.interconnect")
        _str(interconnect["type"], "identity.hardware.interconnect.type")
        _optional_strings(interconnect, "hccl", "identity.hardware.interconnect", nullable=True)

    objective = _object(data["objective"], "user_goal maximize constraints", path="objective")
    _validate_user_goal(objective["user_goal"], "objective.user_goal")
    _str(objective["maximize"], "objective.maximize")
    constraints = _object(objective["constraints"],
                          "golden_pass_required no_regression_axes forbidden_changes latency_slo",
                          path="objective.constraints")
    _bool(constraints["golden_pass_required"], "objective.constraints.golden_pass_required")
    for key in ("no_regression_axes", "forbidden_changes"):
        _strings(constraints[key], f"objective.constraints.{key}")
    # v1.4 latency_slo: absolute latency ceilings {axis: ms}; empty = undeclared.
    # Axis vocabulary is closed upstream; a limit we cannot read as a positive
    # number would silently drop the user's SLO, so reject it here too.
    slo = constraints["latency_slo"]
    _map(slo, "objective.constraints.latency_slo")
    for axis, limit in slo.items():
        _enum(axis, ("ttft", "tpot"), "objective.constraints.latency_slo axis")
        _num(limit, f"objective.constraints.latency_slo.{axis}", 0)
        if limit <= 0:  # a zero ceiling is not a ceiling (upstream requires > 0)
            _fail(f"objective.constraints.latency_slo.{axis}", "expected positive ms")
    workload = _object(data["workload"], "isl osl conc", "dataset_ref anchor_point", path="workload")
    for key in ("isl", "osl", "conc"):
        _int(workload[key], f"workload.{key}")
    _optional_strings(workload, "dataset_ref anchor_point", "workload")

    baseline = _object(data["baseline_reference"], "effective_config metrics noise_band_pct artifacts_dir launch",
                       path="baseline_reference")
    effective = _object(baseline["effective_config"], "serving_flags env launch_recipe code_edits",
                        path="baseline_reference.effective_config")
    for key in ("serving_flags", "env"):
        _map(effective[key], f"baseline_reference.effective_config.{key}")
    _str(effective["launch_recipe"], "baseline_reference.effective_config.launch_recipe")
    for i, edit in enumerate(_list(effective["code_edits"], "baseline_reference.effective_config.code_edits")):
        _map(edit, f"baseline_reference.effective_config.code_edits[{i}]")
    # metrics 允许为空表：上游（tuner）未传基线时，domain 在 setup 自测（measured_fresh）。
    _map(baseline["metrics"], "baseline_reference.metrics")
    _num(baseline["noise_band_pct"], "baseline_reference.noise_band_pct", 0)
    _str(baseline["artifacts_dir"], "baseline_reference.artifacts_dir")
    launch = _object(baseline["launch"], "argv env recipe_ref", "multi_node", path="baseline_reference.launch")
    _strings(launch["argv"], "baseline_reference.launch.argv", nonempty=True, empty=True)
    _map(launch["env"], "baseline_reference.launch.env")
    _str(launch["recipe_ref"], "baseline_reference.launch.recipe_ref")
    if launch.get("multi_node") is not None:
        multi = _object(launch["multi_node"], "mechanism workers", path="baseline_reference.launch.multi_node")
        _str(multi["mechanism"], "baseline_reference.launch.multi_node.mechanism")
        _list(multi["workers"], "baseline_reference.launch.multi_node.workers", nonempty=True)

    protocol = _object(data["measurement_protocol"], "scoring warmup_runs measure_runs golden_check bench_protocol",
                       "note", path="measurement_protocol")
    _str(protocol["scoring"], "measurement_protocol.scoring")
    _int(protocol["warmup_runs"], "measurement_protocol.warmup_runs")
    _int(protocol["measure_runs"], "measurement_protocol.measure_runs", 1)
    _bool(protocol["golden_check"], "measurement_protocol.golden_check")
    _map(protocol["bench_protocol"], "measurement_protocol.bench_protocol", nonempty=True)
    with _metadata(warnings):
        _optional_strings(protocol, "note", "measurement_protocol")
    grant = data["resource_grant"]
    if grant is not None:
        _object(grant, "nodes service_ports ownership release_terms self_test", "lease_window_s",
                path="resource_grant", warnings=warnings)
        _nodes(grant["nodes"], "resource_grant.nodes")
        _map(grant["service_ports"], "resource_grant.service_ports", nonempty=True)
        for host, ports in grant["service_ports"].items():
            _str(host, "resource_grant.service_ports host")
            for i, port in enumerate(_list(ports, f"resource_grant.service_ports.{host}", nonempty=True)):
                _int(port, f"resource_grant.service_ports.{host}[{i}]")
        _optional_int(grant.get("lease_window_s"), "resource_grant.lease_window_s", 1)
        _optional_strings(grant, "ownership release_terms self_test", "resource_grant")
    shared = _object(data["shared_evidence"], "prior_artifacts", path="shared_evidence", warnings=warnings)
    _strings(shared["prior_artifacts"], "shared_evidence.prior_artifacts")
    process = _object(data["process"],
                      "workspace_dir result_path read_only_paths budget time_budget",
                      "scratch_dir evidence_dir prior_state round_budget budget_control deadline_wall_clock_s", path="process")
    if "budget_control" in process:
        from domain_agents.common.budget import validate_control
        try:
            validate_control(process["budget_control"])
        except ValueError as exc:
            raise ContractError(str(exc)) from exc
    if "round_budget" in process:
        with _metadata(warnings):
            if data["schema_version"] != "1.5":
                _fail("schema_version", "round_budget requires brief schema 1.5")
        from domain_agents.common.round_budget import validate_grant
        try:
            validate_grant(process["round_budget"])
            if process["round_budget"]["unit"] != "kernel_operator_e2e/v1" or "attempt_limit" not in process["round_budget"]:
                _fail("process.round_budget", "Kernel requires kernel_operator_e2e/v1 and attempt_limit")
        except ValueError as exc:
            raise ContractError(str(exc)) from exc
    if "budget_control" in process:
        control = process["budget_control"]
        quota = process.get("round_budget", {})
        if (quota.get("semantics") != "cap"
                or control["allocation_id"] != quota.get("allocation_id")
                or control["max_rounds"] != quota.get("assigned_rounds")):
            _fail("process.budget_control", "requires matching cap grant")
    _optional_strings(process, "workspace_dir result_path scratch_dir evidence_dir", "process")
    _optional_strings(process, "prior_state", "process", nullable=True)
    _strings(process["read_only_paths"], "process.read_only_paths")
    _optional_int(process.get("deadline_wall_clock_s"), "process.deadline_wall_clock_s", 1)
    budget = _object(process["budget"], "max_turns", path="process.budget")
    _optional_int(budget.get("max_turns"), "process.budget.max_turns", 1)
    # v1.4 time_budget: run-level clock account; null = no wall-clock budget.
    # remaining_disposable_s may be negative (closing reserve already eating in).
    with _metadata(warnings):
        if process["time_budget"] is not None:
            clock = _object(process["time_budget"], "total_s elapsed_s remaining_disposable_s",
                            path="process.time_budget")
            for key in ("total_s", "elapsed_s"):
                _num(clock[key], f"process.time_budget.{key}", 0)
            _num(clock["remaining_disposable_s"], "process.time_budget.remaining_disposable_s")


def _relative_pointer(value, path: str) -> None:
    _str(value, path)
    # Both grammars on every host: also reject drive-relative C:foo, UNC,
    # device paths, ADS/colon paths, NUL and parent segments (mixed separators).
    if "\x00" in value or ":" in value:
        _fail(path, "expected workspace-relative path without drive/stream or NUL")
    posix, windows = PurePosixPath(value), PureWindowsPath(value)
    if posix.anchor or windows.anchor or ".." in posix.parts or ".." in windows.parts:
        _fail(path, "expected workspace-relative path without escape")
    if not posix.parts or not windows.parts:
        _fail(path, "expected relative file pointer, not workspace itself")
    # Win32 strips terminal spaces/dots, so '.. ' can become a parent step.
    if any(part.endswith((" ", ".")) for part in windows.parts):
        _fail(path, "ambiguous Windows path segment ending in space/dot")


def validate_result(data: dict) -> None:
    """Validate result shape/status; do not load proposals or private payloads."""
    _document(data, "result")
    _object(data, "schema_version brief_id status identity_echo proposals claimed_summary provenance",
            "status_detail iteration_log private_state round_usage", path="result")
    _enum(data["schema_version"], ("1.3", "1.4"), "schema_version")
    if "round_usage" in data:
        if data["schema_version"] != "1.4":
            _fail("schema_version", "round_usage requires result schema 1.4")
        from domain_agents.common.round_budget import validate_usage
        try:
            validate_usage(data["round_usage"])
        except ValueError as exc:
            raise ContractError(str(exc)) from exc
    _str(data["brief_id"], "brief_id")
    _enum(data["status"], ("completed", "partial", "exhausted", "failed", "needs_input"), "status")
    if "status_detail" in data:
        _str(data["status_detail"], "status_detail", empty=True)
    _strings(data["proposals"], "proposals")
    if bool(data["proposals"]) != (data["status"] in ("completed", "partial")):
        _fail("proposals", "inconsistent with status (completed/partial require proposals; negative states forbid them)")
    _optional_strings(data, "iteration_log", "result", nullable=True)
    if data.get("private_state") is not None:
        _relative_pointer(data["private_state"], "private_state")
    echo = _object(data["identity_echo"], "model_name framework_name framework_version nodes", path="identity_echo")
    _optional_strings(echo, "model_name framework_name framework_version", "identity_echo")
    _nodes(echo["nodes"], "identity_echo.nodes")
    # Upstream treats these diagnostic keys as optional; {} and all-null work.
    claimed = _object(data["claimed_summary"], "",
                      "best_proposal_id claimed_e2e_delta_pct claimed_vs best_round claimed_latency "
                      "claimed_throughput",
                      path="claimed_summary")
    _optional_strings(claimed, "best_proposal_id claimed_vs", "claimed_summary", nullable=True)
    if claimed.get("claimed_e2e_delta_pct") is not None:
        _num(claimed["claimed_e2e_delta_pct"], "claimed_summary.claimed_e2e_delta_pct")
    if claimed.get("best_round") is not None:
        _int(claimed["best_round"], "claimed_summary.best_round", 1)
    # Latency claim face (TTFT/TPOT). Optional: absent is legal, so result
    # stays at 1.3. Present means the agent actually measured those axes --
    # give them a contract slot instead of letting the agent invent keys
    # (which the validator then rejects, taking the real numbers down with it).
    if claimed.get("claimed_latency") is not None:
        latency = _object(claimed["claimed_latency"], "",
                          "ttft_ms tpot_ms baseline_ttft_ms baseline_tpot_ms "
                          "ttft_reduction_pct tpot_reduction_pct measured_vs",
                          path="claimed_summary.claimed_latency")
        for key in ("ttft_ms", "tpot_ms", "baseline_ttft_ms", "baseline_tpot_ms"):
            if latency.get(key) is not None:
                _num(latency[key], f"claimed_summary.claimed_latency.{key}", 0)
        # Reduction: positive means faster; sign is not constrained (a slower
        # candidate is a legal claim).
        for key in ("ttft_reduction_pct", "tpot_reduction_pct"):
            if latency.get(key) is not None:
                _num(latency[key], f"claimed_summary.claimed_latency.{key}")
        _optional_strings(latency, "measured_vs", "claimed_summary.claimed_latency",
                          nullable=True)
    # Absolute throughput claim face. Mirrors tuner.domains.result and
    # kernel.delivery.result_object; claimed_e2e_delta_pct stays the only
    # percentage slot, and raw throughput belongs here.
    if claimed.get("claimed_throughput") is not None:
        throughput = _object(claimed["claimed_throughput"], "",
                             "throughput_qps baseline_throughput_qps measured_vs",
                             path="claimed_summary.claimed_throughput")
        for key in ("throughput_qps", "baseline_throughput_qps"):
            if throughput.get(key) is not None:
                _num(throughput[key], f"claimed_summary.claimed_throughput.{key}", 0)
        _optional_strings(throughput, "measured_vs", "claimed_summary.claimed_throughput",
                          nullable=True)
    provenance = _object(data["provenance"], "agent timing budget_exhausted", path="provenance")
    agent = _object(provenance["agent"], "name version runtime", path="provenance.agent")
    _optional_strings(agent, "name version runtime", "provenance.agent")
    timing = _object(provenance["timing"], "started ended wall_clock_s turns_used", path="provenance.timing")
    _optional_strings(timing, "started ended", "provenance.timing")
    for key in ("wall_clock_s", "turns_used"):
        _int(timing[key], f"provenance.timing.{key}")
    _bool(provenance["budget_exhausted"], "provenance.budget_exhausted")


def validate_proposal(data: dict) -> None:
    """Validate a single proposal, not cross-proposal uniqueness or application."""
    _document(data, "proposal")
    _object(data, "id priority title kind change rationale evidence_refs expected_effect internal_validation reversible artifacts",
            path="proposal")
    _optional_strings(data, "id title rationale", "proposal")
    _int(data["priority"], "proposal.priority", 1)
    _enum(data["kind"], ("config_snapshot", "serving_flags", "env", "files"), "proposal.kind")
    change = _object(data["change"], "serving_flags env files", path="proposal.change")
    for key in ("serving_flags", "env"):
        _map(change[key], f"proposal.change.{key}")
    for index, entry in enumerate(_list(change["files"], "proposal.change.files")):
        path = f"proposal.change.files[{index}]"
        _object(entry, "path sha256", "content", path=path)
        _str(entry["path"], path + ".path")
        if type(entry["sha256"]) is not str or re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]) is None:
            _fail(path + ".sha256", "expected 64 lowercase hexadecimal characters")
        if "content" in entry:
            _str(entry["content"], path + ".content", empty=True)
    if data["kind"] == "config_snapshot":
        if not any(change.values()):
            _fail("proposal.change", "config_snapshot must contain at least one nonempty face")
    elif not change[data["kind"]]:
        _fail(f"proposal.change.{data['kind']}", "declared change face must not be empty")
    for key in ("evidence_refs", "artifacts"):
        _strings(data[key], f"proposal.{key}")
    effect = _object(data["expected_effect"], "metric delta_pct confidence conditions", path="proposal.expected_effect")
    _str(effect["metric"], "proposal.expected_effect.metric")
    _num(effect["delta_pct"], "proposal.expected_effect.delta_pct")
    _enum(effect["confidence"], ("high", "medium", "low"), "proposal.expected_effect.confidence")
    _str(effect["conditions"], "proposal.expected_effect.conditions", empty=True)
    iv = _object(data["internal_validation"], "self_tested", "protocol observed", path="proposal.internal_validation")
    _bool(iv["self_tested"], "proposal.internal_validation.self_tested")
    for key in ("protocol", "observed"):
        value = iv.get(key)
        path = f"proposal.internal_validation.{key}"
        if value is None:
            if iv["self_tested"]:
                _fail(path, "required non-null when self_tested=true")
        elif type(value) not in (str, int, float, dict):
            _fail(path, "expected null, string, finite number or object (not bool)")
        elif type(value) in (int, float):
            _num(value, path)
    _bool(data["reversible"], "proposal.reversible")
