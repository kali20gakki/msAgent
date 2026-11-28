"""Adapt an OptiX PD result into one Tuner parameter-delta proposal."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import re
import shlex
import tomllib
from pathlib import Path
from statistics import median

from domain_agents.optix.benchmark_spec import perf_args
from domain_agents.optix.pd_inputs import optix_settings
from tuner.domains.handoff import validate_domain_brief
from tuner.domains.result import validate_domain_proposal
from tuner.state.artifacts import atomic_write_json


def parameter_changes(before, after):
    """Preserve additions and removals without confusing absence with null."""
    if not isinstance(before, dict) or not isinstance(after, dict):
        raise ValueError("OptiX parameters must be objects")
    changes = {}
    for name in sorted(before.keys() | after.keys()):
        if name not in before:
            changes[name] = {"operation": "add", "winner": after[name]}
        elif name not in after:
            changes[name] = {"operation": "remove", "baseline": before[name]}
        elif before[name] != after[name]:
            changes[name] = {"baseline": before[name], "winner": after[name]}
    return changes


def _configured_env_names(launch):
    """Find candidate and deployment env names without copying their values."""
    config = tomllib.loads(launch["config_toml"]).get("vllm_pd", {})
    names = set()

    def collect(value):
        if isinstance(value, list):
            for item in value:
                collect(item)
        elif isinstance(value, dict):
            for key, item in value.items():
                if key == "role":
                    continue
                if isinstance(item, (list, dict)):
                    collect(item)
                else:
                    names.add(key)

    for key in ("env", "env_prefill", "env_decode", "env_proxy"):
        collect(config.get(key, {}))
    for group_name in ("prefill_groups", "decode_groups"):
        for group in config.get(group_name, []):
            collect(group.get("env", {}))
            for node in group.get("nodes", []):
                collect(node.get("env", {}))
    for node in config.get("nodes", []):
        collect(node.get("env", {}))
    collect(config.get("proxy", {}).get("env", {}))
    for node in launch.get("nodes", []):
        collect(node.get("node_config", {}).get("env", {}))
    record = launch.get("execution_record")
    if not isinstance(record, dict) or not isinstance(record.get("parameter_plan"), dict):
        raise ValueError("PD launch archive lacks the effective candidate parameter plan")
    plan = record["parameter_plan"]
    for name, field in plan.items():
        if isinstance(field, dict) and field.get("position") == "env":
            names.add(re.sub(r"_(?:prefill|decode)$", "", name))
    return names


def _script_env(launch, names):
    """Read literal exports from the actual archived per-process start scripts."""
    nodes, files = launch.get("nodes"), launch.get("files")
    if not isinstance(nodes, list) or not nodes or not isinstance(files, dict):
        raise ValueError("PD launch archive lacks per-node start script evidence")
    values = {}
    seen = set()
    for node in nodes:
        role, host = node.get("role"), node.get("ssh_ip")
        script = files.get(node.get("script"))
        if role not in {"prefill", "decode", "proxy"} or not isinstance(host, str) or not isinstance(script, str):
            raise ValueError("PD launch archive has incomplete node or script evidence")
        config = node.get("node_config") or {}
        device_ids = config.get("gpu_ids", [])
        identity = json.dumps(
            [role, host, node.get("docker_container_id"), device_ids, node.get("label")], separators=(",", ":")
        )
        node_seen = set()
        for line in script.splitlines():
            if node_seen and re.match(r"^\s*(?:source\s|\.\s|conda\s+activate\b)", line):
                raise ValueError("PD script changes its environment after tracked exports")
            assignment = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)=", line)
            if assignment and assignment.group(1) in names:
                raise ValueError(f"PD environment assignment for {assignment.group(1)} is not a verifiable export")
            match = re.match(r"^\s*export\s+([A-Za-z_][A-Za-z0-9_]*)=", line)
            if not match or match.group(1) not in names:
                continue
            name = match.group(1)
            if line[:1].isspace():
                raise ValueError(f"PD environment export for {name} may be conditional")
            if "$" in line or "`" in line or ";" in line:
                raise ValueError(f"PD environment export for {name} is not a verifiable literal")
            try:
                tokens = shlex.split(line, comments=True, posix=True)
            except ValueError as exc:
                raise ValueError(f"Invalid PD environment export for {name}") from exc
            if len(tokens) != 2 or tokens[0] != "export" or not tokens[1].startswith(name + "="):
                raise ValueError(f"Ambiguous PD environment export for {name}")
            values[f"env.node.{identity}.{name}"] = tokens[1].split("=", 1)[1]
            seen.add(name)
            node_seen.add(name)
    missing = names - seen
    if missing:
        raise ValueError(f"PD environment exports are missing from launch scripts: {sorted(missing)}")
    return values


def role_env_changes(before_launch, after_launch):
    """Compare explicit effective exports from archived per-node scripts."""
    if "config_toml" not in before_launch and "config_toml" not in after_launch:
        return {}
    if not all(isinstance(launch.get("config_toml"), str) for launch in (before_launch, after_launch)):
        raise ValueError("Both verified PD configuration snapshots are required")
    old_names, new_names = _configured_env_names(before_launch), _configured_env_names(after_launch)
    if not old_names and not new_names:
        return {}
    changes = parameter_changes(_script_env(before_launch, old_names), _script_env(after_launch, new_names))
    for name in changes:
        if re.search(
            r"(?:^|[._])(?:TOKEN|API_KEY|AUTH_TOKEN|ACCESS_TOKEN|SECRET|PASSWORD|PRIVATE_KEY|CREDENTIAL)(?:_|$)",
            name,
            re.I,
        ):
            raise ValueError("Cannot deliver a changed credential as a PD environment delta")
    return changes


def archived_launch_plan(run_dir, launch):
    """Restore scripts omitted from result summaries, binding the exact launch."""
    if "config_toml" not in launch or isinstance(launch.get("files"), dict):
        return launch
    archive_id = launch.get("archive_id")
    if not isinstance(archive_id, str) or Path(archive_id).name != archive_id:
        raise ValueError("PD launch does not identify a valid archived attempt")
    root = (run_dir / "pd_deployments").resolve()
    path = root / archive_id / "deployment.json"
    if (
        not root.is_relative_to(run_dir.resolve())
        or not path.resolve().is_relative_to(root)
        or path.is_symlink()
        or path.parent.is_symlink()
    ):
        raise ValueError("PD launch archive path escapes the run")
    archive = json.loads(path.read_text(encoding="utf-8"))
    identity = (
        "archive_id",
        "round",
        "attempt",
        "candidate_id",
        "purpose",
        "case_id",
        "launch_attempt",
        "config_sha256",
        "config_toml",
        "layout",
    )
    if any(archive.get(key) != launch.get(key) for key in identity):
        raise ValueError("PD launch archive does not match the verified candidate")
    if not isinstance(archive.get("files"), dict):
        raise ValueError("PD launch archive lacks start scripts")
    return archive


def service_command_changes(before_launch, after_launch):
    """Expose changed shared command fragments from the verified configs."""
    old, new = before_launch.get("config_toml"), after_launch.get("config_toml")
    if old is None and new is None:
        return {}
    if not isinstance(old, str) or not isinstance(new, str):
        raise ValueError("Both verified PD configuration snapshots are required")
    configs = [tomllib.loads(value) for value in (old, new)]

    def fragments(config):
        vllm = config.get("vllm", {})
        pd = config.get("vllm_pd", {})
        return {
            "command.vllm.others": vllm.get("command", {}).get("others", ""),
            "command.vllm_pd.vllm_others": pd.get("vllm_others", ""),
        }

    changes = parameter_changes(*(fragments(config) for config in configs))
    for values in changes.values():
        if re.search(r"(?:--(?:api[-_]key|password|secret|hf[-_]token)\b)", str(values), re.I):
            raise ValueError("Cannot deliver a credential as a PD command delta")
    return changes


def matches_tuner_workload(benchmark, expected, before, after, allow_concurrency):
    if benchmark == expected:
        return True
    if not allow_concurrency or not isinstance(benchmark, dict):
        return False
    span = benchmark.get("concurrency_range")
    return (
        benchmark.get("concurrency") is None
        and isinstance(span, list)
        and len(span) == 2
        and all(isinstance(value, int) and not isinstance(value, bool) for value in span)
        and span[0] <= expected["concurrency"] <= span[1]
        and before.get("CONCURRENCY") == after.get("CONCURRENCY") == expected["concurrency"]
        and {k: v for k, v in benchmark.items() if k not in ("concurrency", "concurrency_range")}
        == {k: v for k, v in expected.items() if k not in ("concurrency", "concurrency_range")}
    )


def build_proposal(brief, workspace, run_dir):
    """Use OptiX's verified result and archive; do not re-run its optimizer."""
    from optix.optimizer.agentic.pd_evidence import verification_anchor

    if brief["objective"]["maximize"] not in {"throughput_qps", "output_tokens_per_second"}:
        raise ValueError("OptiX output throughput cannot represent the requested objective")
    if not run_dir.is_relative_to(workspace):
        raise ValueError("OptiX run directory must be inside the domain workspace")
    summary_path = run_dir / "pd_search_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    verification = summary.get("verification") or {}
    try:
        cutoff = float(os.environ.get("TUNER_OPTIX_DEADLINE_EPOCH", "nan"))
    except ValueError:
        cutoff = float("nan")
    budget_fallback = verification.get("status") != "verified" and math.isfinite(cutoff) and time.time() >= cutoff
    if verification.get("status") != "verified" and not budget_fallback:
        raise ValueError("OptiX independent PD verification is incomplete")
    baseline = verification_anchor(run_dir, "baseline")
    winner = verification_anchor(run_dir, "winner")
    before, after = baseline["expected"]["params"], winner["expected"]["params"]
    changes = parameter_changes(before, after)
    forbidden = brief["objective"].get("constraints", {}).get("forbidden_changes", [])
    for item in forbidden:
        matches = (
            [key for key in before.keys() | after.keys() if key.lower().startswith("tensor_parallel_size_")]
            if item == "tp_degree"
            else [item]
        )
        if not matches or any(key not in before or key not in after or before[key] != after[key] for key in matches):
            raise ValueError(f"cannot verify forbidden change: {item}")
    benchmark = baseline["expected"]["benchmark_spec"]
    if benchmark != winner["expected"]["benchmark_spec"] or (
        not budget_fallback and benchmark != verification["benchmark_spec"]
    ):
        raise ValueError("OptiX baseline and winner benchmark differ")
    spec_path = Path(brief["measurement_protocol"]["bench_protocol"]["spec_file"]["path"]).resolve()
    if spec_path not in {Path(p).resolve() for p in brief["process"]["read_only_paths"]}:
        raise ValueError("Tuner benchmark spec is not authorized")
    raw = spec_path.read_bytes()
    perf_args(brief, raw)
    perf = json.loads(raw)["perf"]
    expected = {
        "input_len_avg": perf["input_tokens"],
        "output_len_avg": perf["output_tokens"],
        "num_requests": perf["formal_requests"],
        "concurrency": perf["concurrency"],
        "concurrency_range": None,
    }
    settings = optix_settings(brief) if brief.get("baseline_reference") else {"allow_concurrency_search": False}
    if not matches_tuner_workload(benchmark, expected, before, after, settings["allow_concurrency_search"]):
        raise ValueError("OptiX benchmark differs from Tuner frozen workload")
    if not budget_fallback and (
        verification["winner_params"] != after
        or verification["winner_config_sha256"] != winner["expected"]["config_sha256"]
    ):
        raise ValueError("OptiX verification does not describe the exported winner")
    old_layout, new_layout = baseline["launch_plan"]["layout"], winner["launch_plan"]["layout"]
    before_launch = archived_launch_plan(run_dir, baseline["launch_plan"])
    after_launch = archived_launch_plan(run_dir, winner["launch_plan"])
    changes.update(role_env_changes(before_launch, after_launch))
    changes.update(service_command_changes(baseline["launch_plan"], winner["launch_plan"]))
    if old_layout != new_layout:
        changes["deployment.layout"] = {"baseline": old_layout, "winner": new_layout}
    if not changes:
        raise ValueError("OptiX winner has no change from baseline")
    if budget_fallback:
        best_path = run_dir / "best_result.json"
        best = json.loads(best_path.read_text(encoding="utf-8"))
        match = re.fullmatch(r"(results\.round-\d+\.json)#trials\[(\d+)\]", best.get("source_ref", ""))
        if not match:
            raise ValueError("OptiX winner source is not an archived search trial")
        trial_path = run_dir / match.group(1)
        trial = json.loads(trial_path.read_text(encoding="utf-8"))["trials"][int(match.group(2))]
        speed = (trial.get("performance") or {}).get("generate_speed")
        if (
            trial.get("candidate_id") != best.get("candidate_id")
            or trial.get("params") != after
            or trial.get("error")
            or trial.get("slo_violated") is not False
            or (trial.get("metadata", {}).get("deployment_proposal") or {}).get("purpose", "search") != "search"
        ):
            raise ValueError("OptiX winner is not a cleaned, successful, SLO-compliant search trial")
        if isinstance(speed, bool) or not isinstance(speed, (int, float)) or not math.isfinite(speed) or speed <= 0:
            raise ValueError("OptiX winner is not a cleaned, successful, SLO-compliant search trial")
        if (
            after_launch.get("purpose") != "search"
            or after_launch.get("outcome") != "measured"
            or after_launch.get("cleanup_confirmed") is not True
            or after_launch.get("candidate_id") != best.get("candidate_id")
        ):
            raise ValueError("OptiX winner is not a cleaned, successful, SLO-compliant search trial")
        delta = 0.0
        observed = {
            "metric": "output_tokens_per_second",
            "winner": speed,
            "independent_verification": "incomplete",
            "source_ref": best["source_ref"],
        }
        protocol = "OptiX PD search trial; deadline fallback"
        conditions = "0 为未声明收益占位值；搜索候选待 Tuner 独立验收"
        refs = [str(path.relative_to(workspace)) for path in (best_path, run_dir / "baseline.json", trial_path)]
        if summary_path.is_file():
            refs.append(str(summary_path.relative_to(workspace)))
    else:
        medians = {}
        for side in ("baseline", "winner"):
            group = verification["sides"][side]
            if group.get("status") != "verified":
                raise ValueError(f"OptiX {side} verification is incomplete")
            values = [(record.get("performance") or {}).get("generate_speed") for record in group["measurements"]]
            if not values or any(
                isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) or v <= 0 for v in values
            ):
                raise ValueError(f"OptiX {side} has no valid measured output throughput")
            medians[side] = median(values)
        delta = (medians["winner"] / medians["baseline"] - 1) * 100
        observed = {"metric": "output_tokens_per_second", **medians}
        protocol = "OptiX PD independent repetitions"
        conditions = "OptiX 输出 token/s 独立复测；Tuner 尚未验收；brief throughput_qps 为历史命名"
        refs = [str((run_dir / name).relative_to(workspace)) for name in ("best_result.json", "pd_search_summary.json")]
    proposal = {
        "id": "optix-pd-delta",
        "priority": 1,
        "title": "OptiX PD 参数差异",
        "kind": "pd_parameter_delta",
        "change": {"serving_flags": {}, "env": {}, "files": [], "pd_parameter_delta": changes},
        "rationale": (
            "OptiX 搜索实测候选，因预算到期未完成独立复测；待 Tuner 验收。"
            if budget_fallback
            else "OptiX 真实寻优及独立复测的 P/D 参数差异。"
        ),
        "evidence_refs": refs,
        "expected_effect": {
            "metric": "output_tokens_per_second",
            "delta_pct": delta,
            "confidence": "low",
            "conditions": conditions,
        },
        "internal_validation": {
            "self_tested": True,
            "protocol": protocol,
            "observed": observed,
        },
        "reversible": True,
        "artifacts": refs,
    }
    errors = validate_domain_proposal(proposal, path="proposal")
    if errors:
        raise ValueError(f"invalid PD proposal: {errors}")
    return proposal


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brief", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    brief = json.loads(args.brief.read_text(encoding="utf-8"))
    if validate_domain_brief(brief, path="brief") or brief.get("domain") != "hyperparam":
        raise ValueError("invalid hyperparam brief")
    workspace = Path(brief["process"]["workspace_dir"]).resolve()
    if args.brief.resolve().parent != workspace:
        raise ValueError("brief must be inside the domain workspace")
    run_dir = args.run_dir.resolve()
    proposal = build_proposal(brief, workspace, run_dir)
    target = workspace / "proposals" / "optix-pd-delta.json"
    if target.is_symlink() or not target.resolve().is_relative_to(workspace):
        raise ValueError("proposal path escapes workspace")
    atomic_write_json(target, proposal)
    print(json.dumps({"proposal": str(target.relative_to(workspace)), "candidate": proposal["id"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
