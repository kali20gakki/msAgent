"""Explicit topology, execution namespaces, dependency graph and resource scope."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from pathlib import PurePosixPath
from urllib.parse import urlparse


class PlanError(ValueError):
    pass


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def text(value, name):
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise PlanError(f"{name}: expected a nonempty string without NUL")
    return value


def number(value, name):
    if type(value) not in {int, float} or not math.isfinite(value) or value <= 0:
        raise PlanError(f"{name}: expected a positive finite number")
    return value


def port(value):
    if type(value) is not int or not 1 <= value <= 65535:
        raise PlanError("port must be an integer in 1..65535")
    return value


def integers(values, name):
    if not isinstance(values, list) or any(type(v) is not int or v < 0 for v in values) or len(set(values)) != len(values):
        raise PlanError(f"{name}: expected unique nonnegative integer IDs")
    return values


def env_map(values):
    if not isinstance(values, dict):
        raise PlanError("env must be a string map")
    for key, value in values.items():
        text(key, "env key")
        if "=" in key or not isinstance(value, str) or "\0" in value:
            raise PlanError("invalid environment variable")
        if key in {"TUNER_DOMAIN_REAP_MARK", "TUNER_SERVICE_TOKEN"}:
            raise PlanError("cannot supply process ownership variables")


def argv(values, name):
    if not isinstance(values, list) or not values:
        raise PlanError(f"{name}: expected a nonempty argv list")
    for value in values:
        text(value, name)


def layers(plan):
    pending = {s["id"]: set(s.get("depends_on", [])) for s in plan["services"]}
    done, result = set(), []
    while pending:
        ready = [key for key, deps in pending.items() if deps <= done]
        if not ready:
            raise PlanError("service dependencies contain a cycle or unknown service")
        result.append(ready)
        done.update(ready)
        for key in ready:
            del pending[key]
    return result


def validate_plan(value, grant=None):
    if not isinstance(value, dict):
        raise PlanError("deployment must be an object")
    plan = copy.deepcopy(value)
    if set(plan) - {"schema_version", "mechanism", "lease_seconds", "health_timeout_seconds", "nodes", "services", "endpoint", "interconnect"}:
        raise PlanError("unknown deployment fields")
    if plan.get("schema_version") != "model-service-v1":
        raise PlanError("deployment.schema_version must be model-service-v1")
    if plan.get("mechanism") not in {"single", "replicated", "distributed", "pd_disaggregated"}:
        raise PlanError("unknown deployment mechanism")
    # Legacy lease fields are accepted for stored recipes; execution is unbounded.
    if plan.get("lease_seconds") is not None:
        number(plan["lease_seconds"], "lease_seconds")
    plan["lease_seconds"] = None
    number(plan.get("health_timeout_seconds", 900), "health_timeout_seconds")
    nodes = plan.get("nodes")
    services = plan.get("services")
    if not isinstance(nodes, list) or not nodes or not isinstance(services, list) or not services:
        raise PlanError("deployment requires nonempty nodes and services")
    ids, namespaces, assigned = set(), set(), {}
    for node in nodes:
        if not isinstance(node, dict):
            raise PlanError("nodes must contain objects")
        if set(node) - {"id", "host", "transport", "ssh", "container", "python", "serving_python", "workspace", "cards", "runtime_device_ids", "ports", "env", "model_path", "tools", "role", "npu", "memory_gb_per_card"}:
            raise PlanError("unknown node fields")
        key = text(node.get("id"), "node.id")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key) or key in ids:
            raise PlanError("node IDs must be unique safe names")
        ids.add(key)
        host = text(node.get("host"), "node.host")
        if node.get("transport") not in {"local", "ssh"}:
            raise PlanError("node.transport must be local or ssh")
        if node["transport"] == "ssh":
            ssh = node.get("ssh", {})
            if not isinstance(ssh, dict) or set(ssh) - {"destination", "port"}:
                raise PlanError("ssh must contain destination/port only")
            destination = text(ssh.get("destination", host), "ssh.destination")
            if destination.startswith("-") or destination.split("@")[-1] != host or any(c.isspace() for c in destination):
                raise PlanError("SSH destination must identify the declared host; use ~/.ssh/config for credentials")
            port(ssh.get("port", 22))
        container = node.get("container")
        if container is not None:
            if not isinstance(container, dict) or set(container) - {"name", "id", "image"}:
                raise PlanError("container must contain name/id/image only")
            text(container.get("id") or container.get("name"), "container identity")
            if "id" in container and not re.fullmatch(r"[0-9a-f]{64}", container["id"]):
                raise PlanError("container.id must be a full immutable Docker ID")
            if "name" in container and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", container["name"]):
                raise PlanError("invalid Docker container name")
        text(node.get("python"), "node.python")
        if "serving_python" in node:
            if not PurePosixPath(text(node.get("serving_python"), "node.serving_python")).is_absolute():
                raise PlanError("node.serving_python must be an absolute target path")
        root = text(node.get("workspace"), "node.workspace")
        if not PurePosixPath(root).is_absolute() or len(PurePosixPath(root).parts) < 4 or ".." in PurePosixPath(root).parts:
            raise PlanError("node.workspace must be an absolute dedicated POSIX directory")
        namespace = (host, (container or {}).get("id") or (container or {}).get("name"))
        for other_ns, other_root in namespaces:
            if other_ns == namespace and (root == other_root or root.startswith(other_root.rstrip("/") + "/") or other_root.startswith(root.rstrip("/") + "/")):
                raise PlanError("node workspaces must not overlap in the same namespace")
        namespaces.add((namespace, root))
        cards = integers(node.get("cards"), "node.cards")
        if set(cards) & assigned.get(host, set()):
            raise PlanError("node bindings overlap physical cards")
        assigned.setdefault(host, set()).update(cards)
        runtime = integers(node.get("runtime_device_ids", cards), "runtime_device_ids")
        if len(cards) != len(runtime):
            raise PlanError("physical cards must map one-to-one to runtime IDs")
        node["runtime_device_ids"] = runtime
        ports = node.get("ports")
        if not isinstance(ports, list) or not ports or any(type(p) is not int for p in ports) or len(set(ports)) != len(ports):
            raise PlanError("each node must explicitly reserve ports")
        for entry in ports:
            port(entry)
        env_map(node.get("env", {}))
        if "model_path" in node:
            if not PurePosixPath(text(node["model_path"], "node.model_path")).is_absolute():
                raise PlanError("node.model_path must be an absolute target path")
        if "tools" in node and (not isinstance(node["tools"], list) or any(not isinstance(t, str) or not t for t in node["tools"])):
            raise PlanError("node.tools must be a string list")
    mapping = {n["id"]: n for n in nodes}
    service_ids, endpoints, roles = set(), set(), set()
    for service in services:
        if not isinstance(service, dict):
            raise PlanError("services must contain objects")
        if set(service) - {"id", "node", "role", "argv", "env", "cwd", "cards", "ports", "readiness", "depends_on"}:
            raise PlanError("unknown service fields")
        if service.get("cwd") is not None and (not isinstance(service["cwd"], str) or not PurePosixPath(service["cwd"]).is_absolute()):
            raise PlanError("service.cwd must be an absolute target path")
        key = text(service.get("id"), "service.id")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key) or key in service_ids:
            raise PlanError("service IDs must be unique safe names")
        service_ids.add(key)
        if service.get("node") not in mapping:
            raise PlanError("service references an unknown node")
        node = mapping[service["node"]]
        roles.add(text(service.get("role"), "service.role"))
        argv(service.get("argv"), "service.argv")
        env_map(service.get("env", {}))
        for candidate in (node.get("env", {}), service.get("env", {})):
            if set(candidate) & {"ASCEND_RT_VISIBLE_DEVICES", "NPU_VISIBLE_DEVICES"}:
                raise PlanError("device visibility is derived from service.cards/runtime_device_ids")
        cards = integers(service.get("cards", node["cards"]), "service.cards")
        if not set(cards) <= set(node["cards"]):
            raise PlanError("service cards exceed node allocation")
        service["cards"] = cards
        requested = service.get("ports")
        if not isinstance(requested, list) or not requested or any(type(p) is not int for p in requested) or not set(requested) <= set(node["ports"]):
            raise PlanError("service ports must be explicit subsets of the node reservation")
        for reserved in requested:
            coordinate = (node["host"], reserved)
            if coordinate in endpoints:
                raise PlanError("services cannot share a host port")
            endpoints.add(coordinate)
        readiness = service.get("readiness")
        if not isinstance(readiness, dict) or readiness.get("kind") not in {"http", "tcp", "command", "process"}:
            raise PlanError("service.readiness requires http/tcp/command/process")
        if readiness["kind"] == "http":
            parsed = urlparse(text(readiness.get("url"), "readiness.url"))
            if parsed.scheme != "http" or parsed.port not in requested:
                raise PlanError("health HTTP URL must use a declared service port")
        if readiness["kind"] == "tcp":
            text(readiness.get("host"), "readiness.host")
            if port(readiness.get("port")) not in requested:
                raise PlanError("health TCP port must be declared")
        if readiness["kind"] == "command":
            argv(readiness.get("argv"), "readiness.argv")
        deps = service.get("depends_on", [])
        if not isinstance(deps, list) or any(not isinstance(v, str) for v in deps):
            raise PlanError("depends_on must be a list of service IDs")
    if {s["node"] for s in services} != set(mapping):
        raise PlanError("every declared node must participate in deployment")
    endpoint = plan.get("endpoint")
    if not isinstance(endpoint, dict) or endpoint.get("service") not in service_ids:
        raise PlanError("endpoint.service must identify the public API service")
    text(endpoint.get("host"), "endpoint.host")
    public = next(s for s in services if s["id"] == endpoint["service"])
    if port(endpoint.get("port")) not in public["ports"]:
        raise PlanError("endpoint.port must be reserved by the public service")
    if not isinstance(endpoint.get("model"), str) or not endpoint["model"]:
        raise PlanError("endpoint.model must identify the served model")
    if plan["mechanism"] == "pd_disaggregated" and not {"prefill", "decode", "router"} <= roles:
        raise PlanError("PD deployment requires explicit prefill, decode and router services")
    interconnect = plan.get("interconnect")
    if interconnect is not None:
        if not isinstance(interconnect, dict) or set(interconnect) - {"type", "hccl"}:
            raise PlanError("interconnect must contain type/hccl only")
        text(interconnect.get("type"), "interconnect.type")
        if interconnect.get("hccl") is not None:
            text(interconnect["hccl"], "interconnect.hccl")
    layers(plan)
    if grant is not None:
        granted = {n["host"]: set(n["cards"]) for n in grant["nodes"]}
        assigned = {}
        for node in nodes:
            host = node["host"]
            if host not in granted or not set(node["cards"]) <= granted[host]:
                raise PlanError("deployment host/cards exceed resource_grant")
            if set(node["cards"]) & assigned.get(host, set()):
                raise PlanError("node bindings overlap physical cards")
            assigned.setdefault(host, set()).update(node["cards"])
            if not set(node["ports"]) <= set(grant["service_ports"].get(host, [])):
                raise PlanError("deployment ports exceed resource_grant")
        if assigned != granted:
            raise PlanError("deployment must cover the granted hosts/cards")
    return plan


def candidate_overlay(base, candidate):
    """A Kernel implementation overlay cannot silently change deployment roles.

    Serving-policy proposals need a richer per-role protocol. Code candidates
    may alter only isolated loader/cache paths and working directories.
    """
    candidate = validate_plan(candidate)
    original = validate_plan(base)
    clean = copy.deepcopy(candidate)
    allowed = {"PYTHONPATH", "LD_LIBRARY_PATH", "ASCEND_CUSTOM_OPP_PATH", "TRITON_CACHE_DIR"}
    nodes = {node["id"]: node for node in original["nodes"]}
    old_services = {service["id"]: service for service in original["services"]}
    for service in clean["services"]:
        if service["id"] not in old_services:
            raise PlanError("candidate cannot add deployment services")
        old = old_services[service["id"]]
        node = nodes[old["node"]]
        prefix = PurePosixPath(node["workspace"])
        env = service.get("env", {})
        prior = old.get("env", {})
        for key in set(env) | set(prior):
            if env.get(key) == prior.get(key):
                continue
            if key not in allowed or key not in env:
                raise PlanError("code candidate may change isolated loader/cache variables only")
            for path in env[key].split(":"):
                if not path or not PurePosixPath(path).is_relative_to(prefix) or ".." in PurePosixPath(path).parts:
                    raise PlanError("candidate loader paths must stay inside the target workspace")
        if service.get("cwd") != old.get("cwd"):
            cwd = PurePosixPath(service.get("cwd", ""))
            if not cwd.is_absolute() or not cwd.is_relative_to(prefix) or ".." in cwd.parts:
                raise PlanError("candidate cwd must stay inside the target workspace")
        for key in ("env", "cwd"):
            if key in old:
                service[key] = copy.deepcopy(old[key])
            else:
                service.pop(key, None)
    if clean != original:
        raise PlanError("candidate changed frozen deployment topology, argv or resources")
    return candidate


def hardware_nodes(plan):
    """Public handoff has host-level nodes; execution namespaces stay in recipe."""
    hosts = {}
    for node in plan["nodes"]:
        host = node["host"]
        item = hosts.setdefault(host, {"host": host, "role": node.get("role", "worker"),
                                      "npu": node.get("npu", "unknown"), "cards": []})
        item["cards"] = sorted(set(item["cards"]) | set(node["cards"]))
        if node.get("memory_gb_per_card") is not None:
            item["memory_gb_per_card"] = node["memory_gb_per_card"]
        if node.get("container") and "container" not in item:
            item["container"] = {k: v for k, v in node["container"].items() if k in {"name", "image"}}
            if not item["container"]:
                del item["container"]
    return list(hosts.values())


def resources(plan):
    nodes = [{"host": node["host"], "cards": node["cards"]} for node in hardware_nodes(plan)]
    ports = {}
    for node in plan["nodes"]:
        ports[node["host"]] = sorted(set(ports.get(node["host"], [])) | set(node["ports"]))
    return nodes, ports


def from_resolved(resolved, *, host=None, workspace=None, lease_seconds=None, python=None):
    """Legacy single-process launch remains usable by the shared Kernel CLI."""
    if resolved.get("deployment") is not None:
        return validate_plan(resolved["deployment"])
    import socket
    import sys
    cards = [int(v) for v in str(resolved["npu_devices"]).split(",")]
    env = dict(resolved.get("env", {}))
    env.pop("ASCEND_RT_VISIBLE_DEVICES", None)
    env.pop("NPU_VISIBLE_DEVICES", None)
    endpoint = {"service": "model", "host": (resolved.get("aisbench_args") or {}).get("host", "127.0.0.1"),
                "port": int(resolved["port"]), "model": resolved["served_model_name"]}
    return validate_plan({"schema_version": "model-service-v1", "mechanism": "single", "lease_seconds": lease_seconds,
        "nodes": [{"id": "local", "host": host or socket.gethostname(), "transport": "local",
                   "python": python or sys.executable, "workspace": workspace or "/tmp/tuner/model-service",
                   "cards": cards, "runtime_device_ids": cards, "ports": [endpoint["port"]], "env": env,
                   "model_path": resolved["model_path"]}],
        "services": [{"id": "model", "node": "local", "role": "model", "argv": resolved["serve_command"],
                      **({"cwd": resolved["cwd"]} if resolved.get("cwd") is not None else {}),
                      "ports": [endpoint["port"]], "readiness": {"kind": "http",
                      "url": f"http://127.0.0.1:{endpoint['port']}/v1/models", "model": endpoint["model"]}}],
        "endpoint": endpoint})
