"""Resolve an accepted domain delivery into an owned verification deployment."""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import re
from pathlib import Path, PurePosixPath

from domain_agents.common.model_service.plan import fingerprint, from_resolved, validate_plan
from tuner.domains.handoff import PROTECTED_ENV, binding_warnings


def bound_path(root, name):
    path = (root / name).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError(f"Verification input escapes its workspace: {name}")
    return path


def document(root, name):
    return json.loads(bound_path(root, name).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(root, brief_path, result_path):
    workspace = brief_path.parent.resolve()
    result = document(workspace, str(result_path))
    (proposal_ref,) = result["proposals"]
    brief = document(root, str(brief_path))
    recipe = bound_path(root, brief["baseline_reference"]["launch"]["recipe_ref"])
    spec = bound_path(root, "bench_spec.json")
    workload = (brief["measurement_protocol"].get("bench_protocol") or {}).get("spec_file") or {}
    if workload.get("sha256") and workload["sha256"] != sha(spec):
        raise ValueError("Verification workload differs from the frozen brief")
    refs = {p.relative_to(root).as_posix(): sha(p) for p in
            (brief_path, result_path, bound_path(workspace, proposal_ref), recipe, spec)}
    proposal = document(workspace, proposal_ref)
    if result.get("status") not in {"completed", "partial"}:
        raise ValueError("Verification target requires an accepted positive result")
    if proposal["kind"] == "config_snapshot" and proposal["change"]["files"]:
        evidence = bound_path(workspace, str(bound_path(root, brief["process"]["evidence_dir"])))
        receipt = bound_path(evidence, "workflow/runtime-install.json")
        refs[receipt.relative_to(root).as_posix()] = sha(receipt)
    from domain_agents.optix import LEGACY_REPLAY_REF, REPLAY_REF

    extras = []
    native = any(ref in proposal["artifacts"] for ref in (REPLAY_REF, LEGACY_REPLAY_REF)) and brief.get("domain") == "hyperparam"
    if native:
        extras = [bound_path(workspace, ref) for ref in proposal["artifacts"]]
        refs.update({path.relative_to(root).as_posix(): sha(path) for path in extras})
    elif proposal["kind"] == "pd_parameter_delta":
        summary = next(ref for ref in proposal["artifacts"] if Path(ref).name == "pd_search_summary.json")
        pd_root = bound_path(workspace, summary).parent
        best = document(pd_root, "best_result.json")
        filename, match = best["source_ref"].split("#trials[")
        if not re.fullmatch(r"results\.round-\d+\.json", filename) or not re.fullmatch(r"\d+\]", match):
            raise ValueError("Invalid OptiX winner reference")
        trial = document(pd_root, filename)["trials"][int(match[:-1])]
        archive_id = trial["metadata"]["launch_plan"]["archive_id"]
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", archive_id) or archive_id in {".", ".."}:
            raise ValueError("Invalid OptiX deployment archive")
        archive = bound_path(pd_root, f"pd_deployments/{archive_id}/deployment.json")
        extras = [bound_path(pd_root, ref) for ref in ("best_result.json", filename, "pd_search_summary.json")]
        extras.append(archive)
        refs.update({str(p.relative_to(root)): sha(p) for p in extras})
    return {
        "brief": brief_path.relative_to(root).as_posix(), "result": result_path.relative_to(root).as_posix(),
        "recipe": recipe.relative_to(root).as_posix(), "proposal": proposal_ref,
        "files": refs, "pd": [p.relative_to(root).as_posix() for p in extras],
    }


def _launch_flags(argv, baseline, flags):
    """Retain the trusted executable/model and unchanged arguments byte-for-byte."""
    if flags == baseline:
        return list(argv)
    if not set(baseline) <= set(flags):
        raise ValueError("Candidate launch omits frozen baseline flags")
    remaining = dict(flags)
    output = []
    i = 0
    while i < len(argv):
        token = argv[i]
        i += 1
        if not token.startswith("--"):
            output.append(token)
            continue
        key = token[2:].split("=", 1)[0]
        original = [token]
        if "=" not in token and i < len(argv) and not argv[i].startswith("--"):
            original.append(argv[i])
            i += 1
        if key not in remaining:
            if key in flags:
                raise ValueError(f"Ambiguous repeated launch flag: {key}")
            output.extend(original)
        elif remaining[key] == baseline.get(key):
            remaining.pop(key)
            output.extend(original)
        else:
            output.extend(_flag(key, remaining.pop(key)))
    for key, value in remaining.items():
        output.extend(_flag(key, value))
    return output


def _flag(key, value):
    if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]*", key):
        raise ValueError(f"Unsupported flag: {key}")
    if value is True:
        return [f"--{key}"]
    if value is False:
        return []
    if value is None:
        raise ValueError(f"Ambiguous value for --{key}")
    return [f"--{key}={json.dumps(value) if isinstance(value, (list, dict)) else value}"]


def _snapshot_plan(plan, brief, change):
    base = brief["baseline_reference"]["effective_config"]
    flags = change["serving_flags"]
    for warning in binding_warnings(base["env"], change["env"], "后置验证"):
        logging.getLogger(__name__).warning("%s", warning)
    # Keep node-specific bindings in the plan even when a snapshot is sparse.
    env = {k: v for k, v in change["env"].items() if k not in PROTECTED_ENV}
    base_env = {k: v for k, v in base["env"].items() if k not in PROTECTED_ENV}
    if len(plan["services"]) != 1:
        if flags != base["serving_flags"] or env != base_env:
            raise ValueError("Multi-service config_snapshot needs explicit per-service changes")
        return
    service = plan["services"][0]
    endpoint = plan["endpoint"]
    for key in {"port", "host", "served-model-name", "model", "config"}:
        if flags.get(key) != base["serving_flags"].get(key):
            if key != "port" or str(flags[key]) != str(endpoint["port"]):
                raise ValueError(f"Candidate changes frozen endpoint or model via --{key}")
    service["argv"] = _launch_flags(service["argv"], base["serving_flags"], flags)
    if env != base_env:
        node = next(n for n in plan["nodes"] if n["id"] == service["node"])
        node["env"] = {k: v for k, v in node.get("env", {}).items() if k not in base_env}
        service["env"] = {**{k: v for k, v in service.get("env", {}).items() if k not in base_env}, **env}


def _pd_script_resources(script, port, pool, allowed_ports):
    """Check the device and port literals emitted by OptiX's launch templates."""
    public = {int(n) for n in re.findall(r"(?<![\w-])--port(?:=|[ \t]+)([0-9]+)\b", script)}
    internal = {int(n) for n in re.findall(r'--data-parallel-rpc-port(?:=|[ \t]+)([0-9]+)\b', script)}
    internal.update(int(n) for n in re.findall(r'"kv_port"\s*:\s*([0-9]+)\b', script))
    if public != {port} or not internal <= allowed_ports:
        raise ValueError("OptiX archived script uses a port outside the frozen topology")
    if pool is None:
        return []
    selections = re.findall(r"\bASCEND_RT_VISIBLE_DEVICES=['\"]?([0-9]+(?:,[0-9]+)*)\b", script)
    if len(selections) != 1:
        raise ValueError("OptiX archived compute script lacks an explicit device assignment")
    selected = list(map(int, selections[0].split(",")))
    if len(set(selected)) != len(selected) or not set(selected) <= set(pool):
        raise ValueError("OptiX archived script exceeds the frozen device pool")
    bases = re.findall(r"\bASCEND_BASE_PORT=['\"]?([0-9]+)\b", script)
    if any(not set(range(int(n), int(n) + len(selected))) <= allowed_ports for n in bases):
        raise ValueError("OptiX archived script exceeds the frozen Ascend port range")
    return selected


def _pd_plan(root, sources, base, proposal):
    best, trials, summary, archive = [document(root, ref) for ref in sources]
    verification = summary["verification"]
    text = archive["config_toml"]
    if (verification["status"] != "verified" or verification["winner_params"] != best["params"]
            or verification["winner_config_sha256"] != archive["config_sha256"]
            or hashlib.sha256(text.encode()).hexdigest() != archive["config_sha256"]
            or archive.get("purpose") != "search" or archive.get("outcome") != "measured"
            or archive.get("cleanup_confirmed") is not True or archive["candidate_id"] != best["candidate_id"]):
        raise ValueError("OptiX winner archive does not match the verified delivery")
    trial = trials["trials"][int(best["source_ref"].split("#trials[")[1][:-1])]
    reference = trial["metadata"]["launch_plan"]
    if (trial["params"] != best["params"] or trial["candidate_id"] != best["candidate_id"]
            or any(reference.get(k) != archive.get(k) for k in ("archive_id", "config_sha256", "layout"))):
        raise ValueError("OptiX launch identity differs from the winner trial")
    changes = proposal["change"]["pd_parameter_delta"]
    for key, pair in changes.items():
        actual = archive["layout"] if key == "deployment.layout" else best["params"][key]
        if pair["winner"] != actual:
            raise ValueError(f"OptiX winner parameter differs: {key}")
    if base["mechanism"] != "pd_disaggregated":
        raise ValueError("OptiX PD winner requires a frozen PD topology")

    # Replay the archived scripts, including backend arguments and router wiring.
    # The old PIDs, launch paths, and cleanup scripts are never replayed.
    original_services = base["services"]
    base["services"] = []
    nodes = {node["id"]: node for node in base["nodes"]}
    payloads = {}
    for entry in archive["nodes"]:
        role = "router" if entry["role"] == "proxy" else entry["role"]
        if role not in {"prefill", "decode", "router"}:
            raise ValueError(f"Unknown OptiX winner role: {role}")
        port = int(entry["port"])
        matches = []
        for original in original_services:
            node = nodes[original["node"]]
            container = node.get("container") or {}
            if (original["role"] == role and node["host"] == entry["ssh_ip"]
                    and port in node["ports"] and node.get("transport") == "ssh"
                    and node.get("ssh", {}).get("destination") == f"{entry['ssh_user']}@{entry['ssh_ip']}"
                    and node.get("ssh", {}).get("port", 22) == int(entry["ssh_port"])
                    and (entry.get("docker_container_id") or None) in (
                        {value for value in (container.get("id"), container.get("name")) if value}
                        if container else {None})):
                matches.append(original)
        node_ids = {match["node"] for match in matches}
        if len(node_ids) != 1 or (role == "router" and len(matches) != 1):
            raise ValueError("OptiX winner placement cannot be bound uniquely to the frozen topology")
        template = next((match for match in matches if port in match["ports"]), matches[0])
        script = entry["script"]
        if not re.fullmatch(r"[A-Za-z0-9_.-]+\.sh", script):
            raise ValueError("Invalid OptiX winner script name")
        payload = {script: archive["files"][script]}
        if role == "router":
            for name in ("load_balance_proxy_server_example.py", "load_balance_proxy_layerwise_server_example.py"):
                payload[name] = archive["files"][name]
            if port != base["endpoint"]["port"] or template["id"] != base["endpoint"]["service"]:
                raise ValueError("OptiX winner changed the frozen public endpoint")
        service_id = template["id"] if role == "router" else f"pd-{len(base['services'])}"
        service = {k: copy.deepcopy(template[k]) for k in ("node", "role", "cards", "env") if k in template}
        node = nodes[template["node"]]
        pool = entry["node_config"]["gpu_ids"] if role != "router" else None
        selected = _pd_script_resources(payload[script], port, pool, set(node["ports"]))
        if role != "router":
            mapping = dict(zip(node["runtime_device_ids"], node["cards"], strict=True))
            if not set(pool) <= mapping.keys():
                raise ValueError("OptiX winner device pool exceeds the frozen node")
            service["cards"] = [mapping[card] for card in selected]
        service.update(id=service_id, argv=["bash", "-l", f"./{script}"], ports=[port], readiness={
            "kind": "http", "url": f"http://127.0.0.1:{port}/{'healthcheck' if role == 'router' else 'health'}",
        })
        payloads[service_id] = payload
        base["services"].append(service)
    if sum(service["role"] == "router" for service in base["services"]) != 1:
        raise ValueError("OptiX winner requires one frozen router")
    for service in base["services"]:
        if service["role"] == "router":
            service["depends_on"] = [other["id"] for other in base["services"] if other["role"] != "router"]
    return payloads


def _verify_installed_delivery(context, result, proposal):
    """Read-only counterpart of install_best; never writes the promoted runtime."""
    from domain_agents.kernel.context import digest
    from domain_agents.kernel.contracts import ContractError, read_json
    from domain_agents.kernel import runtime_install

    receipt = read_json(context.evidence / 'workflow/runtime-install.json')
    expected = {'brief_sha256': digest(context.brief), 'result_sha256': digest(result),
                'proposal_sha256': digest(proposal), 'state': 'installed'}
    if any(receipt.get(k) != v for k, v in expected.items()):
        raise ContractError('verification requires a matching runtime installation receipt')
    files = {}
    for entry in proposal['change']['files']:
        parts = PurePosixPath(entry['path']).parts
        if 'vllm_ascend' not in parts:
            raise ContractError('verification requires an explicit vllm_ascend file path')
        name = runtime_install._name('/'.join(parts[parts.index('vllm_ascend'):]))
        if name in files:
            raise ContractError('duplicate runtime install destination')
        files[name] = entry['sha256']
    targets = runtime_install._plan(context)
    if set(receipt['nodes']) != {n['id'] for n in targets}:
        raise ContractError('installation receipt does not cover the deployment')
    for node in targets:
        saved = receipt['nodes'][node['id']]
        observed = runtime_install._rpc(context, node, {'action': 'capture', 'files': files, 'backup': saved['backup']})
        if observed['root'] != saved['root'] or observed['files'] != files or saved['files'] != files:
            raise ContractError('installed candidate fingerprint changed')


def load(root, workspace, target, lease_seconds):
    for ref, digest in target["files"].items():
        if sha(bound_path(root, ref)) != digest:
            raise ValueError(f"Accepted delivery input changed: {ref}")
    brief = document(root, target["brief"])
    resolved = document(root, target["recipe"])
    result = document(root, target["result"])
    agent_workspace = bound_path(root, target["brief"]).parent
    proposal = document(agent_workspace, target["proposal"])
    grant = copy.deepcopy(brief["resource_grant"])
    grant["lease_window_s"] = None
    plan = from_resolved(resolved, host=grant["nodes"][0]["host"], workspace=str(workspace / "nodes"),
                         lease_seconds=lease_seconds)
    from domain_agents.optix import LEGACY_REPLAY_REF, REPLAY_REF

    payloads = {}
    native = any(ref in proposal["artifacts"] for ref in (REPLAY_REF, LEGACY_REPLAY_REF)) and brief.get("domain") == "hyperparam"
    if native:
        from domain_agents.optix.delivery import replay

        plan = replay(plan, brief, proposal, agent_workspace, for_execution=True)
    elif proposal["kind"] == "config_snapshot":
        _snapshot_plan(plan, brief, proposal["change"])
        if proposal["change"]["files"]:
            if (proposal["change"]["serving_flags"] != brief["baseline_reference"]["effective_config"]["serving_flags"]
                    or proposal["change"]["env"] != brief["baseline_reference"]["effective_config"]["env"]):
                raise ValueError("Installed file delivery cannot change its frozen launch environment")
            from domain_agents.kernel.context import KernelContext

            context = KernelContext.from_brief(brief, root)
            _verify_installed_delivery(context, result, proposal)
    elif proposal["kind"] == "pd_parameter_delta":
        payloads = _pd_plan(root, target["pd"], plan, proposal)
    else:
        raise ValueError(f"Unsupported verification delivery: {proposal['kind']}")
    plan = validate_plan(plan, grant)
    resolved["deployment"] = plan
    if native:
        from tuner.final_compose import _flags_from_command

        concurrency = (proposal["internal_validation"].get("observed") or {}).get("candidate_concurrency")
        if concurrency is not None:
            spec = document(root, "bench_spec.json")["perf"]
            if type(concurrency) is not int or not 1 <= concurrency or (
                concurrency != spec["concurrency"] and concurrency > spec["formal_requests"]
            ):
                raise ValueError("Invalid OptiX candidate concurrency")
            resolved["optix_verification_concurrency"] = concurrency
        caps = [_flags_from_command(service["argv"]).get("max-model-len")
                for service in plan["services"] if service["role"] in {"model", "prefill", "decode"}]
        if caps and all(caps):
            resolved["serve_args"]["max_model_len"] = min(map(int, caps))
    elif proposal["kind"] == "pd_parameter_delta":
        # Archived argv is a shell payload, not a vLLM argv. Recover any explicit
        # output capacity from the exact rendered command, clamped by the recipe.
        caps = [int(n) for files in payloads.values() for name, content in files.items() if name.endswith(".sh")
                for n in re.findall(r"--max-model-len(?:=|[ \t]+)['\"]?([0-9]+)\b", content)]
        if caps:
            resolved["serve_args"]["max_model_len"] = min(caps)
    endpoint = plan["endpoint"]
    resolved["aisbench_args"].update(host=endpoint["host"], port=endpoint["port"], model_name=endpoint["model"])
    if proposal["kind"] == "config_snapshot" and len(plan["services"]) == 1:
        flags = proposal["change"]["serving_flags"]
        if "max-model-len" in flags:
            resolved["serve_args"]["max_model_len"] = int(flags["max-model-len"])
    return resolved, grant, proposal["id"], fingerprint(proposal), payloads
