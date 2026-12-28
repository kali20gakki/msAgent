"""Resolve an accepted domain delivery into an owned verification deployment."""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import re
from pathlib import Path

from domain_agents.common.model_service.plan import fingerprint, from_resolved, validate_plan
from tuner.domains.handoff import PROTECTED_ENV, binding_warnings
from tuner.domains.registry import builtin_registry
from tuner.domains.bench_spec import workload_root
from tuner.domains.result import delivery_status, proposal_refs


def bound_path(root, name):
    path = (root / name).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError(f"Verification input escapes its workspace: {name}")
    return path


def document(root, name):
    return json.loads(bound_path(root, name).read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(root, brief_path, result_path, *, rejected=()):
    workspace = brief_path.parent.resolve()
    result = document(workspace, str(result_path))
    # Collect has already selected one usable proposal. Keep the raw result for receipts.
    (proposal_ref,) = [ref for ref in proposal_refs(result) if isinstance(ref, str) and ref not in rejected]
    brief = document(root, str(brief_path))
    recipe = bound_path(root, brief["baseline_reference"]["launch"]["recipe_ref"])
    protocol = brief.get("measurement_protocol")
    bench = protocol.get("bench_protocol") if isinstance(protocol, dict) else None
    workload = bench.get("spec_file") if isinstance(bench, dict) else None
    spec = workload_root(root, workspace, brief) / "bench_spec.json"
    refs = {p.relative_to(root).as_posix(): sha(p) for p in
            (brief_path, result_path, bound_path(workspace, proposal_ref), recipe)}
    if spec.is_file():
        spec = bound_path(root, spec)
        refs[spec.relative_to(root).as_posix()] = sha(spec)
        if isinstance(workload, dict) and workload.get("sha256") and workload["sha256"] != sha(spec):
            logging.getLogger(__name__).warning("验证负载回显与 bench_spec 不符，使用实际冻结件")
    else:
        logging.getLogger(__name__).warning("缺少 bench_spec，后置验证按冻结起服配方读取负载")
    proposal = document(workspace, proposal_ref)
    if delivery_status(result) not in {"completed", "partial"}:
        raise ValueError("Verification target requires an accepted positive result")
    if proposal["kind"] == "config_snapshot" and proposal["change"].get("files"):
        evidence = bound_path(workspace, str(bound_path(root, brief["process"]["evidence_dir"])))
        receipt_path = evidence / "workflow/runtime-install.json"
        if not receipt_path.is_file():
            raise ValueError(
                "kernel delivery has file changes but workflow/runtime-install.json is missing"
            )
        receipt = bound_path(evidence, "workflow/runtime-install.json")
        refs[receipt.relative_to(root).as_posix()] = sha(receipt)
    extras = []
    adapter = builtin_registry().delivery_adapter_for(brief.get("domain"), proposal)
    if adapter is not None:
        extras = [bound_path(workspace, ref) for ref in adapter.verification_artifacts(proposal)]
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
        logging.getLogger(__name__).warning("复测快照省略基线参数，沿用原始启动命令中的对应值")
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
            if key in flags and flags[key] != baseline.get(key):
                # Repeated arguments must agree with the candidate. Leaving
                # the last old value in place could silently undo the change.
                output.extend(_flag(key, flags[key]))
            else:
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
    if value is True:
        return [f"--{key}"]
    if value is False:
        return []
    return [f"--{key}={json.dumps(value) if isinstance(value, (list, dict)) else value}"]


def _snapshot_plan(plan, brief, change):
    base = brief["baseline_reference"]["effective_config"]
    from tuner.final_compose import _PROTECTED_FLAGS, _usable_flag

    flags = dict(base["serving_flags"])
    updates = change.get("serving_flags", {})
    if not isinstance(updates, dict):
        logging.getLogger(__name__).warning("复测启动参数格式异常，沿用冻结参数")
        updates = {}
    for key, value in updates.items():
        if flags.get(key) == value:
            continue
        if (key.replace("_", "-").removeprefix("no-") in _PROTECTED_FLAGS
                or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]*", key)
                or value is None or not _usable_flag(key, value)):
            logging.getLogger(__name__).warning("后置验证忽略不可用或已冻结的参数 --%s", key)
            continue
        flags[key] = value
    candidate_env = change.get("env", base["env"])
    if not isinstance(candidate_env, dict):
        logging.getLogger(__name__).warning("复测环境变量格式异常，沿用冻结环境")
        candidate_env = base["env"]
    for warning in binding_warnings(base["env"], candidate_env, "后置验证"):
        logging.getLogger(__name__).warning("%s", warning)
    env = {}
    for key, value in candidate_env.items():
        if key in PROTECTED_ENV:
            continue
        if not isinstance(value, str) or "\x00" in value or not key or "=" in key or "\x00" in key:
            logging.getLogger(__name__).warning("后置验证忽略无效环境变量 %s", key)
            if key in base["env"]:
                env[key] = base["env"][key]
            continue
        env[key] = value
    base_env = {k: v for k, v in base["env"].items() if k not in PROTECTED_ENV}
    if len(plan["services"]) != 1:
        if flags != base["serving_flags"] or env != base_env:
            raise ValueError("Multi-service config_snapshot needs explicit per-service changes")
        return
    service = plan["services"][0]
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
    """Read-only verification shared with kernel runtime installation."""
    from domain_agents.kernel import runtime_install

    runtime_install.verify_installed(context, result, proposal)


def load(root, workspace, target, lease_seconds):
    brief = document(root, target["brief"])
    for ref, digest in target["files"].items():
        path = bound_path(root, ref)
        if sha(path) != digest:
            if (brief.get("domain") == "kernel" and path.name == "runtime-install.json"
                    and path == bound_path(root, Path(brief["process"]["evidence_dir"]) / "workflow/runtime-install.json")):
                # The installed state and actual code are checked below.
                logging.getLogger(__name__).warning("Kernel 安装回执内容变化，继续复核实际安装文件")
                continue
            raise ValueError(f"Accepted delivery input changed: {ref}")
    resolved = document(root, target["recipe"])
    result = document(root, target["result"])
    agent_workspace = bound_path(root, target["brief"]).parent
    proposal = document(agent_workspace, target["proposal"])
    grant = copy.deepcopy(brief["resource_grant"])
    grant["lease_window_s"] = None
    plan = from_resolved(resolved, host=grant["nodes"][0]["host"], workspace=str(workspace / "nodes"),
                         lease_seconds=lease_seconds)
    payloads = {}
    adapter = builtin_registry().delivery_adapter_for(brief.get("domain"), proposal)
    if adapter is not None:
        plan = adapter.verification_plan(root, resolved, plan, brief, proposal, agent_workspace)
    elif proposal["kind"] == "config_snapshot":
        if proposal["change"].get("files"):
            # Verify the installed patch under the frozen launch environment.
            base = brief["baseline_reference"]["effective_config"]
            if any(proposal["change"].get(k) != base[k] for k in ("serving_flags", "env")):
                logging.getLogger(__name__).warning("Kernel 启动参数回显不同，保留冻结环境复测")
            from domain_agents.kernel.context import KernelContext

            context = KernelContext.from_brief(brief, root)
            _verify_installed_delivery(context, result, proposal)
        else:
            _snapshot_plan(plan, brief, proposal["change"])
    elif proposal["kind"] == "pd_parameter_delta":
        payloads = _pd_plan(root, target["pd"], plan, proposal)
    else:
        raise ValueError(f"Unsupported verification delivery: {proposal['kind']}")
    plan = validate_plan(plan, grant)
    resolved["deployment"] = plan
    if adapter is None and proposal["kind"] == "pd_parameter_delta":
        # Archived argv is a shell payload, not a vLLM argv. Recover any explicit
        # output capacity from the exact rendered command, clamped by the recipe.
        caps = [int(n) for files in payloads.values() for name, content in files.items() if name.endswith(".sh")
                for n in re.findall(r"--max-model-len(?:=|[ \t]+)['\"]?([0-9]+)\b", content)]
        if caps:
            resolved["serve_args"]["max_model_len"] = min(caps)
    endpoint = plan["endpoint"]
    resolved["aisbench_args"].update(host=endpoint["host"], port=endpoint["port"], model_name=endpoint["model"])
    # A file delivery runs under the frozen recipe. Its echoed flags are not launch arguments.
    if (adapter is None and proposal["kind"] == "config_snapshot"
            and not proposal["change"].get("files") and len(plan["services"]) == 1):
        from tuner.final_compose import _usable_flag
        flags = proposal["change"].get("serving_flags")
        if isinstance(flags, dict) and _usable_flag("max-model-len", flags.get("max-model-len")):
            resolved["serve_args"]["max_model_len"] = int(flags["max-model-len"])
    candidate = proposal.get("id")
    if not isinstance(candidate, str) or not candidate.strip():
        candidate = Path(target["proposal"]).stem
    return resolved, grant, candidate, fingerprint(proposal), payloads
