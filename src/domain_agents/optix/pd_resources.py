"""Map Tuner's explicit PD service allocation to OptiX node identities."""

from __future__ import annotations

from domain_agents.common.model_service.plan import resources, validate_plan


def port_allowed(grant, host, port):
    """Allow dynamic ports only on hosts named in the resource grant."""
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        return False
    hosts = {node["host"] for node in grant.get("nodes", [])}
    if grant.get("port_policy") == "all":
        return host in hosts
    return port in grant["service_ports"].get(host, [])


def validate_pd_grant(plan, grant):
    nodes, ports = resources(plan)
    if nodes != grant["nodes"]:
        raise ValueError("deployment resources differ from lease")
    actual = {host: set(values) for host, values in grant["service_ports"].items()}
    original = {host: set(values) for host, values in ports.items()}
    if grant.get("port_policy") != "all" and actual != original:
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


def assign_pd_rpc_ports(nodes, grant):
    """Allocate starter RPC blocks from the role's permitted port space.

    Baseline service ports remain frozen. OptiX's flat-pool planner reserves a
    full device-wide block even for a single TP process, so reserve that same
    width here. In all-port mode OptiX may re-plan these blocks per candidate.
    """
    import copy

    mapped = copy.deepcopy(nodes)
    permitted = {host: set(values) for host, values in grant["service_ports"].items()}
    occupied = {}
    total = sum(len(node["runtime_device_ids"]) for node in mapped)
    for node in mapped:
        used = occupied.setdefault(node["host"], set())
        used.update(node["ports"])
        # Match OptiX plan_node_ports' coordinator reservations.
        used.update(range(12345, 12345 + total))
        used.update(range(13345, 13345 + total))
    if grant.get("port_policy") == "all":
        # OptiX can re-plan these blocks; placement checks actual ports at launch.
        for host in occupied:
            if not any(n["host"] == host for n in grant.get("nodes", [])):
                raise ValueError(f"OptiX PD host {host} is outside the Tuner lease")
            permitted[host] = set(range(34300, 65536))
            permitted[host].update((12345, 13345))
    for node in mapped:
        if node["role"] == "proxy":
            continue
        host = node["host"]
        coordinator = 12345 if node["role"] == "prefill" else 13345
        if coordinator not in permitted.get(host, set()):
            raise ValueError(f"OptiX PD requires an explicitly reserved coordinator port {host}:{coordinator}")
        width = len(node["runtime_device_ids"])
        available = permitted.get(host, set()) - occupied[host]
        base = next(
            (p for p in sorted(available) if p >= 1024 and width > 0 and set(range(p, p + width)) <= available), None
        )
        if base is None:
            raise ValueError(f"OptiX PD requires an additional reserved {width}-port RPC block on {host}")
        node["rpc_port"] = base
        occupied[host].update(range(base, base + width))
    return mapped


def validate_optix_ports(simulator, grant):
    """Validate every port used by the OptiX PD plugin against the Tuner lease.

    Mirror the plugin's placement calculation, including one Ascend port per
    device and each group's DP RPC port. This must run on the configured
    simulator before its first remote operation.
    """
    used = set()

    def reserve(host, port):
        if not isinstance(port, int) or isinstance(port, bool) or not 1 <= port <= 65535:
            raise ValueError("invalid OptiX PD port")
        if not port_allowed(grant, host, port):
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


def check_optix_port_availability(deployment, used, directory):
    """Probe only the candidate's ports inside its bound target containers."""
    import copy
    from domain_agents.common.model_service import DeploymentManager

    plan = copy.deepcopy(deployment)
    for node in plan["nodes"]:
        node["ports"] = sorted(set(node["ports"]) | {port for host, port in used if host == node["host"]})
    report = DeploymentManager(directory).probe(plan)
    for node in plan["nodes"]:
        ports = report["nodes"][node["id"]].get("ports", {})
        busy = [p for host, p in used if host == node["host"] and ports.get(str(p)) is not True]
        if busy:
            raise ValueError(f"OptiX PD ports unavailable on {node['host']}: {busy}")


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
    if not actual or not actual <= expected:
        raise ValueError("OptiX PD runtime devices differ from the Tuner lease")
    return actual
