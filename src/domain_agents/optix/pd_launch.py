"""Compare OptiX-rendered compute launches with Tuner's frozen PD baseline."""

from __future__ import annotations

import json
import re
import shlex
from urllib.parse import urlsplit

from domain_agents.common.model_service.plan import validate_plan
from domain_agents.optix.delivery import _flags


_TUNABLE = frozenset({"max-num-seqs", "max-num-batched-tokens"})
_DEVICE_ENV = frozenset({"ASCEND_RT_VISIBLE_DEVICES", "NPU_VISIBLE_DEVICES"})


def _canonical_flag(name, value):
    if name == "kv-transfer-config" and isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError("PD KV transfer configuration is not JSON") from exc
    return str(value)


def validate_rendered_compute_script(script, service):
    """Require same static CLI flags and explicitly frozen environment values."""
    match = re.search(r"(?m)^ASCEND_RT_VISIBLE_DEVICES=[^\n]*\bvllm\s+serve\s", script)
    if not match:
        raise ValueError("OptiX PD compute script has no recognizable vLLM command")
    command = shlex.split(script[match.start() :].replace("\\\n", " "))
    if len(command) < 4 or command[1:3] != ["vllm", "serve"]:
        raise ValueError("OptiX PD compute command is ambiguous")
    actual = _flags(command[1:])
    baseline = _flags(service["argv"])
    if command[3] != service["argv"][2] or set(actual) != set(baseline):
        raise ValueError("OptiX PD compute flags differ from frozen Tuner service")
    for name, value in baseline.items():
        if name not in _TUNABLE and _canonical_flag(name, value) != _canonical_flag(name, actual[name]):
            raise ValueError(f"OptiX PD static flag differs from frozen service: {name}")
    exports = {}
    for line in script.splitlines():
        match = re.fullmatch(r"export ([A-Za-z_][A-Za-z0-9_]*)=(.*)", line.strip())
        if not match:
            continue
        tokens = shlex.split(match.group(2))
        if len(tokens) == 1:
            exports[match.group(1)] = tokens[0]
    for name, value in (service.get("env") or {}).items():
        if name not in _DEVICE_ENV and exports.get(name) != value:
            raise ValueError(f"OptiX PD environment differs from frozen service: {name}")


def validate_optix_compute_launches(simulator, deployment):
    """Render the actual plugin scripts without starting any remote process."""
    plan = validate_plan(deployment)
    nodes = {node["id"]: node for node in plan["nodes"]}
    services = {}
    for service in plan["services"]:
        if service["role"] not in {"prefill", "decode"}:
            continue
        port = urlsplit(service["readiness"]["url"]).port
        key = (service["role"], nodes[service["node"]]["host"], port)
        if key in services:
            raise ValueError("ambiguous frozen PD service endpoint")
        services[key] = service
    seen = set()
    # run_pd_trial clears vllm_others before simulator.run because role options
    # were already transported via OPTIX_SERVE_ARGS; render exactly that state.
    previous = simulator.vllm_others
    simulator.vllm_others = ""
    try:
        for role, prefix in (("prefill", "P"), ("decode", "D")):
            tp = getattr(simulator, f"_{role}_tp_size")
            dp = getattr(simulator, f"_{role}_dp_size")
            for group_index, group in enumerate(getattr(simulator.config, role + "_groups")):
                rank = 0
                for node in group.nodes:
                    count = min(len(node.gpu_ids) // tp, dp - rank)
                    for local_rank in range(count):
                        resource = simulator._calc_process_resources(prefix, node, local_rank)
                        key = (role, node.ssh_ip, resource["port"])
                        if key not in services or key in seen:
                            raise ValueError("OptiX PD compute process differs from frozen service")
                        script = simulator._build_run_shell(
                            prefix, node, dp_rank=rank + local_rank, group_idx=group_index, **resource
                        )
                        validate_rendered_compute_script(script, services[key])
                        seen.add(key)
                    rank += count
    finally:
        simulator.vllm_others = previous
    if seen != set(services):
        raise ValueError("OptiX PD compute launch set differs from frozen services")
