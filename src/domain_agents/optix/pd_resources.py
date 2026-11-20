"""Map Tuner's explicit PD service allocation to OptiX node identities."""

from __future__ import annotations

from urllib.parse import urlsplit

from domain_agents.common.model_service.plan import resources, validate_plan


def pd_nodes_from_plan(deployment, grant):
    """Return explicit per-service nodes without guessing devices or network ports.

    This is an input adapter only. Its output is not an executable OptiX
    configuration: KV-transfer ports and benchmark settings require separate
    verification before an experiment may be launched.
    """
    plan = validate_plan(deployment)
    if plan["mechanism"] != "pd_disaggregated":
        raise ValueError("PD deployment is required")
    nodes, ports = resources(plan)
    if nodes != grant["nodes"] or ports != grant["service_ports"]:
        raise ValueError("deployment resources differ from lease")
    by_id = {node["id"]: node for node in plan["nodes"]}
    mapped = []
    for service in plan["services"]:
        role = service["role"]
        if role not in {"prefill", "decode", "router"}:
            raise ValueError(f"unsupported service role: {role}")
        node = by_id[service["node"]]
        if node["transport"] != "ssh":
            raise ValueError("OptiX PD execution requires an explicit SSH transport")
        connection = node.get("ssh") or {}
        destination = connection.get("destination")
        if not isinstance(destination, str) or destination.count("@") != 1:
            raise ValueError("OptiX PD requires an explicit user@host SSH destination")
        ssh_user, ssh_host = destination.split("@", 1)
        if not ssh_user or not ssh_host or ssh_host != node["host"]:
            raise ValueError("SSH destination must match the leased host")
        physical = node["cards"]
        runtime = node["runtime_device_ids"]
        assigned = service["cards"]
        mapping = dict(zip(physical, runtime, strict=True))
        mapped.append(
            {
                "service_id": service["id"],
                "role": "proxy" if role == "router" else role,
                "host": node["host"],
                "runtime_device_ids": [mapping[card] for card in assigned],
                "ports": list(service["ports"]),
                "node_id": node["id"],
                "ssh_ip": ssh_host,
                "ssh_user": ssh_user,
                "ssh_port": connection.get("port", 22),
                "container": node.get("container"),
                "argv": list(service["argv"]),
                "env": dict(service.get("env", {})),
            }
        )
    return mapped


def validate_optix_ports(simulator, grant):
    """Validate every port used by the OptiX PD plugin against the Tuner lease.

    Mirror the plugin's placement calculation, including one Ascend port per
    device and each group's DP RPC port. This must run on the configured
    simulator before its first remote operation.
    """
    permitted = {host: set(ports) for host, ports in grant["service_ports"].items()}
    used = set()

    def reserve(host, port):
        if not isinstance(port, int) or isinstance(port, bool) or not 1 <= port <= 65535:
            raise ValueError("invalid OptiX PD port")
        if port not in permitted.get(host, set()):
            raise ValueError(f"OptiX PD port {host}:{port} is outside the Tuner lease")
        if (host, port) in used:
            raise ValueError(f"OptiX PD port collision at {host}:{port}")
        used.add((host, port))

    for role, prefix in (("prefill", "P"), ("decode", "D")):
        tp = getattr(simulator, "_" + role + "_tp_size")
        dp = getattr(simulator, "_" + role + "_dp_size")
        for group in getattr(simulator.config, role + "_groups"):
            if group.nodes:
                reserve(group.nodes[0].ssh_ip, group.dp_rpc_port)
            placed = 0
            for node in group.nodes:
                base = node.ascend_base_port
                if base is None:
                    base = simulator.config.ASCEND_DEFAULT_BASE_PORT
                for rank in range(len(node.gpu_ids)):
                    reserve(node.ssh_ip, base + rank)
                slots = min(len(node.gpu_ids) // tp, dp - placed)
                for local_rank in range(slots):
                    allocation = simulator._calc_process_resources(prefix, node, local_rank)
                    if len(allocation["gpu_ids"]) != tp:
                        raise ValueError("incomplete OptiX TP device assignment")
                    for key in ("port", "kv_port", "rpc_port"):
                        reserve(node.ssh_ip, allocation[key])
                placed += slots
            if placed != dp:
                raise ValueError("OptiX did not place all DP ranks")
    reserve(simulator.config.proxy.ssh_ip, simulator.config.proxy.service_port)
    return used


def validate_optix_devices(simulator, deployment):
    """Check the configured PD groups stay within the leased runtime devices."""
    plan = validate_plan(deployment)
    expected = set()
    containers = {}
    for node in plan["nodes"]:
        container = node.get("container") or {}
        container_id = container.get("id")
        if container and not container_id:
            raise ValueError("PD container must have an immutable ID")
        key = (node["host"], container_id)
        containers[key] = True
        expected.update((node["host"], container_id, device) for device in node["runtime_device_ids"])
    actual = set()
    for role in ("prefill", "decode"):
        for group in getattr(simulator.config, role + "_groups"):
            for node in group.nodes:
                key = (node.ssh_ip, node.docker_container_id)
                if key not in containers:
                    raise ValueError("OptiX PD host/container differs from the Tuner deployment")
                for device in node.gpu_ids:
                    identity = (*key, device)
                    if identity in actual:
                        raise ValueError("OptiX PD runtime device is assigned more than once")
                    actual.add(identity)
    if actual != expected:
        raise ValueError("OptiX PD runtime devices differ from the Tuner lease")
    return actual


def validate_optix_service_endpoints(planned, deployment, grant):
    """Require the plugin's process placement to match the frozen services.

    Lease membership alone is insufficient: swapping the P and D service ports
    or device assignments inside a lease still changes the benchmark target.
    This does not establish equivalence of launch commands or environments.
    """
    plan = validate_plan(deployment)
    mapped = {node["service_id"]: node for node in pd_nodes_from_plan(plan, grant)}
    expected = set()
    for service in plan["services"]:
        binding = mapped[service["id"]]
        url = (service.get("readiness") or {}).get("url")
        try:
            port = urlsplit(url).port if isinstance(url, str) else None
        except ValueError as exc:
            raise ValueError("invalid frozen service readiness endpoint") from exc
        if port is None or port not in service["ports"]:
            raise ValueError("frozen service needs an explicit readiness port")
        container = binding["container"] or {}
        if container and not container.get("id"):
            raise ValueError("frozen container requires an immutable ID")
        expected.add(
            (
                binding["role"],
                binding["host"],
                binding["ssh_user"],
                binding["ssh_port"],
                container.get("id"),
                port,
                tuple(sorted(binding["runtime_device_ids"])),
            )
        )
    actual = set()
    for item in planned:
        node = item["node_config"]
        actual.add(
            (
                item["role"],
                node["ssh_ip"],
                node["ssh_user"],
                node["ssh_port"],
                node.get("docker_container_id"),
                item["port"],
                tuple(sorted(item.get("devices", ()))),
            )
        )
    if len(actual) != len(planned) or len(expected) != len(plan["services"]) or actual != expected:
        raise ValueError("OptiX service endpoints or role devices differ from frozen Tuner deployment")
    return actual


def validate_optix_model_identity(simulator, deployment):
    """Require the same served model and per-role model path as Tuner."""
    plan = validate_plan(deployment)
    if getattr(simulator, "_pipeline_plans", None):
        raise ValueError("pipeline-specific OptiX models need separate equivalence validation")
    if simulator.served_model_name != plan["endpoint"]["model"]:
        raise ValueError("OptiX served model name differs from Tuner endpoint")
    for service in plan["services"]:
        if service["role"] in {"prefill", "decode"}:
            argv = service["argv"]
            if len(argv) < 3 or argv[:2] != ["vllm", "serve"] or argv[2] != simulator.model_path:
                raise ValueError("OptiX model path differs from frozen Tuner service")
