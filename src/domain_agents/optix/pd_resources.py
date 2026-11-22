"""Map Tuner's explicit PD service allocation to OptiX node identities."""

from __future__ import annotations

from domain_agents.common.model_service.plan import resources, validate_plan


def optix_extra_ports(deployment):
    """Native flat-pool DP coordinator ports for a single-card 1P1D layout.

    Other layouts require a topology-aware allocator; fail closed rather than
    authorize guessed ports. The plugin still validates its actual placement.
    """
    plan = validate_plan(deployment)
    if plan["mechanism"] != "pd_disaggregated":
        raise ValueError("PD deployment is required")
    by_id = {node["id"]: node for node in plan["nodes"]}
    roles = {role: [s for s in plan["services"] if s["role"] == role]
             for role in ("prefill", "decode")}
    if any(len(roles[role]) != 1 or len(roles[role][0]["cards"]) != 1 for role in roles):
        raise ValueError("OptiX port allocation currently supports one single-card service per PD role")
    result = {}
    for role, port in (("prefill", 12345), ("decode", 13345)):
        host = by_id[roles[role][0]["node"]]["host"]
        result.setdefault(host, []).append(port)
    return result


def validate_pd_grant(plan, grant):
    nodes, ports = resources(plan)
    if nodes != grant["nodes"]:
        raise ValueError("deployment resources differ from lease")
    actual = {host: set(values) for host, values in grant["service_ports"].items()}
    original = {host: set(values) for host, values in ports.items()}
    if actual == original:
        return
    authorized = {host: set(values) for host, values in ports.items()}
    for host, extra in optix_extra_ports(plan).items():
        authorized[host].update(extra)
    if actual != authorized:
        raise ValueError("deployment resources differ from lease")


def pd_nodes_from_plan(deployment, grant):
    """Return explicit per-service nodes without guessing devices or network ports.

    This is an input adapter only. Its output is not an executable OptiX
    configuration: KV-transfer ports and benchmark settings require separate
    verification before an experiment may be launched.
    """
    plan = validate_plan(deployment)
    if plan["mechanism"] != "pd_disaggregated":
        raise ValueError("PD deployment is required")
    validate_pd_grant(plan, grant)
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
