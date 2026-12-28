"""Export and replay a native trial through Tuner's proposal contract."""
import json
import logging
from pathlib import Path

from domain_agents.common.model_service.manager import save
from .selection import build_selection_receipt, write_decision, write_effective
from tuner.domains.result import validate_domain_proposal
from tuner.domains.bench_spec import read_perf, workload_root
from tuner.executors.post_run_target import sha
from tuner.final_compose import _flags_from_command

from . import LEGACY_REPLAY_REF, REPLAY_REF
from .trial import BENCHMARK_RESULT, apply_changes, authorized, pd_execution_plan, read


def _flags_delta(before, after):
    delta = {}
    for name in sorted(before.keys() | after.keys()):
        if name not in before:
            delta[name] = {"operation": "add", "winner": after[name]}
        elif name not in after:
            delta[name] = {"operation": "remove", "baseline": before[name]}
        elif before[name] != after[name]:
            delta[name] = {"baseline": before[name], "winner": after[name]}
    return delta


def service_env(plan, service):
    node = next(node for node in plan["nodes"] if node["id"] == service["node"])
    return {**node.get("env", {}), **service.get("env", {})}


def _change(baseline, plan, brief):
    before = {service["id"]: service for service in baseline["services"]}
    after = {service["id"]: service for service in plan["services"]}
    if plan["mechanism"] == "pd_disaggregated":
        delta = {}
        for identity, service in after.items():
            previous = before[identity]
            for name, pair in _flags_delta(_flags_from_command(previous["argv"]),
                                           _flags_from_command(service["argv"])).items():
                delta[f"{identity}:{name}"] = pair
            for name, pair in _flags_delta(service_env(baseline, previous), service_env(plan, service)).items():
                delta[f"{identity}:env:{name}"] = pair
            if previous["cards"] != service["cards"]:
                delta[f"{identity}:cards"] = {"baseline": previous["cards"], "winner": service["cards"]}
        if not delta:
            raise ValueError("no PD service parameter changed")
        return "pd_parameter_delta", {"pd_parameter_delta": delta, "serving_flags": {}, "env": {}, "files": []}
    (identity,) = after
    effective = brief["baseline_reference"]["effective_config"]
    flags = _flags_from_command(after[identity]["argv"])
    keys = list(_flags_delta(_flags_from_command(before[identity]["argv"]), flags))
    env_delta = _flags_delta(service_env(baseline, before[identity]), service_env(plan, after[identity]))
    if not keys and not env_delta:
        raise ValueError("no service parameter changed")
    env = dict(effective["env"])
    for name, pair in env_delta.items():
        if pair.get("operation") == "remove":
            env.pop(name, None)
        else:
            env[name] = pair["winner"]
    return "config_snapshot", {
        "serving_flags": flags, "env": env, "files": [], "changed_keys": keys,
        "baseline_flags": {key: effective["serving_flags"][key] for key in keys if key in effective["serving_flags"]},
    }


def update_resolved(resolved, baseline, plan):
    applied_env = []
    if plan["mechanism"] == "single" and not resolved.get("deployment"):
        (service,) = plan["services"]
        resolved["serve_command"] = list(service["argv"])
        flags = _flags_from_command(service["argv"])
        resolved["tensor_parallel_size"] = int(flags.get("tensor-parallel-size", 1))
        resolved["npu_devices"] = ",".join(map(str, service["cards"]))
        env = dict(resolved.get("env") or {})
        serving_env_delta = dict(resolved.get("serving_env_delta") or {})
        for key, pair in _flags_delta(service_env(baseline, baseline["services"][0]),
                                      service_env(plan, service)).items():
            if pair.get("operation") == "remove":
                env.pop(key, None)
                serving_env_delta[key] = None
            else:
                env[key] = pair["winner"]
                serving_env_delta[key] = pair["winner"]
            applied_env.append(key)
        resolved["env"] = env
        if serving_env_delta:
            resolved["serving_env_delta"] = serving_env_delta
        else:
            resolved.pop("serving_env_delta", None)
    else:
        resolved["deployment"] = plan
    return applied_env


def replay(baseline, brief, proposal, workspace, *, for_execution=False):
    """Rebuild the verified candidate against the consumer's deployment plan."""
    root = Path(workspace).resolve()
    (ref,) = verification_artifacts(proposal)
    path = (root / ref).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError("native replay record is outside its workspace")
    record = json.loads(path.read_bytes())
    plan = apply_changes(baseline, record["changes"], record["parameters"], brief)
    kind, change = _change(baseline, plan, brief)
    # Compare executable changes only. A summary of which flags changed
    # is neither input to replay nor part of the service configuration.
    declared = proposal["change"]
    defaults = {"serving_flags": {}, "env": {}, "files": [], "pd_parameter_delta": None}
    if proposal["kind"] != kind or any(
        (declared.get(k) or default) != (change.get(k) or default)
        for k, default in defaults.items()
    ):
        raise ValueError("native replay differs from the proposal")
    if declared != change:
        logging.getLogger(__name__).warning("OptiX 提案说明与重放结果不同，沿用重放的启动参数")
    if for_execution and plan["mechanism"] == "pd_disaggregated":
        return pd_execution_plan(plan, record["pd_nodes"], brief["resource_grant"])
    return plan


def accepts(proposal):
    """Recognize replay artifacts generated by this domain."""
    return bool(verification_artifacts(proposal))


def verification_artifacts(proposal):
    """Only the replay record is read to construct the verification deployment."""
    refs = proposal.get("artifacts")
    if isinstance(refs, (str, dict)):
        refs = [refs]
    if not isinstance(refs, list):
        return []
    names = [item.get("path") if isinstance(item, dict) else item for item in refs]
    names = {ref.strip().removeprefix("./") for ref in names if isinstance(ref, str)}
    if REPLAY_REF in names and LEGACY_REPLAY_REF in names:
        logging.getLogger(__name__).warning("OptiX 同时登记新旧重放件，使用当前版本")
    return [ref for ref in (REPLAY_REF, LEGACY_REPLAY_REF) if ref in names][:1]


def verification_plan(root, resolved, baseline, brief, proposal, workspace):
    """Rebuild the measured deployment and its verification workload."""
    plan = replay(baseline, brief, proposal, workspace, for_execution=True)
    validation = proposal.get("internal_validation")
    observed = validation.get("observed") if isinstance(validation, dict) else None
    concurrency = observed.get("candidate_concurrency") if isinstance(observed, dict) else None
    if concurrency is not None:
        try:
            spec = read_perf(workload_root(root, workspace, brief), resolved)
            if type(concurrency) is int and concurrency >= 1 and (
                concurrency == spec["concurrency"] or concurrency <= spec["formal_requests"]
            ):
                resolved["verification_concurrency"] = concurrency
            else:
                logging.getLogger(__name__).warning("OptiX 并发建议不可用，沿用冻结并发")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logging.getLogger(__name__).warning("无法读取并发参照，沿用原负载：%s", exc)
    caps = [_flags_from_command(service["argv"]).get("max-model-len")
            for service in plan["services"] if service["role"] in {"model", "prefill", "decode"}]
    if caps and all(caps):
        try:
            cap = min(map(int, caps))
            resolved.setdefault("serve_args", {})["max_model_len"] = cap
        except (TypeError, ValueError, OverflowError) as exc:
            logging.getLogger(__name__).warning("无法推导复测上下文长度，保留配方原值：%s", exc)
    return plan


def compose_delivery(resolved, brief, proposal, workspace):
    """Apply the accepted proposal to the final deployment recipe."""
    from domain_agents.common.model_service.plan import from_resolved

    baseline = from_resolved(resolved, host=brief["resource_grant"]["nodes"][0]["host"])
    plan = replay(baseline, brief, proposal, workspace)
    env_keys = update_resolved(resolved, baseline, plan)
    changes = proposal["change"].get("pd_parameter_delta") or proposal["change"].get("changed_keys")
    return {"changed_keys": list(changes) if isinstance(changes, (list, dict)) else [], "env_keys": env_keys}


def export(tuning, stop_reason):
    summary = tuning.summarize(stop_reason, for_delivery=True)
    from .workload import RECOMMENDATION, recommend

    workload_path = tuning.workspace / RECOMMENDATION
    workload_path.unlink(missing_ok=True)
    workload = {"workload_recommendation": None}
    if summary["status"] != "improved":
        return {"proposal": None, "status": summary["status"], **workload}
    winner = summary["candidate"]
    observed = {
        "output_tokens_per_second": winner["metrics"]["throughput_median"],
        "baseline_output_tokens_per_second": summary["baseline"]["metrics"]["throughput_median"],
        "candidate_concurrency": winner["concurrency"],
        "baseline_concurrency": summary["baseline"]["concurrency"],
    }
    for axis in ("ttft", "tpot"):
        key = f"{axis}_median_ms"
        if key in winner["metrics"]["latency"]:
            observed[f"{axis}_ms"] = winner["metrics"]["latency"][key]

    def deliver_workload(proposal_sha256=None):
        recommendation = recommend(winner, tuning.case, tuning.latency_limits, tuning.brief,
                                   proposal_sha256=proposal_sha256)
        if recommendation:
            save(workload_path, recommendation)
            workload["workload_recommendation"] = RECOMMENDATION

    if not winner["changes"]:
        evidence = {"id": winner["id"], "internal_validation": {"observed": observed}}
        decision = build_selection_receipt(tuning.brief, evidence, proposal_ref=None, proposal_sha256=None)
        if decision["selected"]:
            deliver_workload()
        selected = workload["workload_recommendation"] is not None
        return {
            "proposal": None, "status": "exhausted", "proposals": [],
            "status_detail": "Verified concurrency recommendation selected; no service proposal"
            if selected else "No eligible concurrency or service proposal",
            "workload_selected": selected, **workload,
        }

    trial_dir = tuning.output / winner["id"]
    plan = apply_changes(tuning.baseline, winner["changes"], tuning.inputs["parameters"], tuning.brief)
    if read(trial_dir / "deployment.json") != plan:
        raise ValueError("winner replay differs from its measured deployment")
    kind, change = _change(tuning.baseline, plan, tuning.brief)
    refs = [REPLAY_REF, "trials/summary.json"]
    for trial_id in (*summary["baseline"]["repeat_ids"], *winner["repeat_ids"]):
        folder = tuning.output / trial_id
        result_ref = BENCHMARK_RESULT if (folder / BENCHMARK_RESULT).is_file() else "result.json"
        refs.extend((folder / name).relative_to(tuning.workspace).as_posix()
                    for name in ("trial.json", result_ref, "deployment.json", "execution-plan.json"))
        for ref in read(folder / "trial.json").get("evidence", []):
            path = Path(ref).resolve()
            if path.is_relative_to(tuning.workspace.resolve()) and path.is_file():
                refs.append(path.relative_to(tuning.workspace.resolve()).as_posix())
    refs = list(dict.fromkeys(refs))
    proposal = {
        "id": "optix-best", "priority": 1, "title": "OptiX service tuning",
        "kind": kind, "change": change, "rationale": "AISBench repeat measurement at baseline and candidate concurrency",
        "evidence_refs": [], "artifacts": refs, "reversible": True,
        "expected_effect": {"metric": "output_tokens_per_second", "delta_pct": summary["output_token_gain_pct"],
                            "confidence": "medium", "conditions": "Measured using baseline and candidate respective concurrency"},
        "internal_validation": {"self_tested": True, "protocol": "Tuner AISBench paired measurement",
                                "observed": observed},
    }
    errors = validate_domain_proposal(proposal, path="native proposal")
    if errors:
        raise ValueError(f"invalid native proposal: {errors}")
    ref = "proposals/optix-best.json"
    path = tuning.workspace / ref
    save(tuning.workspace / REPLAY_REF, {
        "changes": winner["changes"], "parameters": tuning.inputs["parameters"],
        "pd_nodes": tuning.inputs["pd_nodes"],
    })
    save(path, proposal)
    proposal_sha256 = sha(path)
    decision = build_selection_receipt(tuning.brief, proposal, proposal_ref=ref, proposal_sha256=proposal_sha256)
    if decision["selected"]:
        deliver_workload(proposal_sha256)
    write_decision(tuning.workspace, decision)
    recipe = read(authorized(tuning.brief, tuning.brief["baseline_reference"]["launch"]["recipe_ref"]))
    update_resolved(recipe, tuning.baseline, plan)
    caps = [_flags_from_command(service["argv"]).get("max-model-len")
            for service in plan["services"] if service["role"] in {"model", "prefill", "decode"}]
    if caps and all(caps):
        recipe.setdefault("serve_args", {})["max_model_len"] = min(map(int, caps))
    write_effective(tuning.workspace, recipe if decision["selected"] else None)
    return {"proposal": ref if decision["selected"] else None, "status": decision["directive"], **workload}
