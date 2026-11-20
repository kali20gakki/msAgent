"""Explicit Kernel target bindings; hardware identity never implies SSH access."""

from __future__ import annotations

import base64
import json
import os
import re
import shlex
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from .context import digest, plan_signature
from .contracts import ContractError, atomic_json, finite_number, require
from .execution import run_command


def relative(value: str) -> str:
    if (not isinstance(value, str) or not value or "\\" in value or ":" in value
            or PurePosixPath(value).is_absolute() or any(p in {"", ".", ".."} for p in value.split("/"))):
        raise ContractError("target paths must be normalized relative POSIX paths")
    return value


def validate_targets(context, plan, *, require_identity=True):
    mode = plan.get("execution_mode")
    if mode not in {"multi_node_npu", "multi_node_cpu_fixture"}:
        raise ContractError("targets require multi_node_npu or multi_node_cpu_fixture")
    targets = require(plan, "targets", list)
    if plan.get("test_scope") not in {"independent", "collective"}:
        raise ContractError("test_scope must be independent or collective")
    if len(targets) < 2:
        raise ContractError("multi-node execution requires at least two targets")
    grant = context.brief["resource_grant"]
    fixture = mode == "multi_node_cpu_fixture"
    if fixture and grant is not None:
        raise ContractError("CPU fixtures cannot consume a hardware grant")
    if not fixture and not grant:
        raise ContractError("multi_node_npu requires resource_grant")
    granted = {n["host"]: set(n["cards"]) for n in (grant or {}).get("nodes", [])}
    used, ids, roots = {}, set(), set()
    if not fixture and len(granted) < 2:
        raise ContractError("multi_node_npu requires at least two granted hosts")
    for index, target in enumerate(targets):
        key = require(target, "id", str)
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key) or key in ids:
            raise ContractError("target IDs must be unique safe names")
        ids.add(key)
        host = require(target, "host", str)
        transport = target.get("transport")
        if transport not in {"local", "ssh"} or (fixture and transport != "local"):
            raise ContractError("transport must be local or ssh; CPU fixture targets must be local")
        python = require(target, "python", str)
        if not python or "\0" in python:
            raise ContractError("target.python must identify the target interpreter")
        container = target.get("container_id")
        if container is not None and (not isinstance(container, str) or not re.fullmatch(r"[0-9a-f]{64}", container)):
            raise ContractError("container_id must be an immutable full Docker container ID")
        root = require(target, "root", str)
        if transport == "local" and container is None:
            path = context.writable(root)
            if not path.is_relative_to(context.scratch / "targets") or path == context.scratch / "targets":
                raise ContractError("local target root must be a dedicated scratch/targets child")
            root = str(path)
        else:
            path = PurePosixPath(root)
            if not path.is_absolute() or len(path.parts) < 4 or ".." in path.parts:
                raise ContractError("remote root must be an explicit dedicated absolute POSIX directory")
            root = str(path)
        connection = target.get("ssh", {})
        if transport == "ssh":
            destination = require(connection, "destination", str)
            if (destination.startswith("-") or destination.split("@")[-1] != host
                    or any(c.isspace() for c in destination) or "\0" in destination):
                raise ContractError("SSH destination must explicitly identify the granted host")
            port = connection.get("port", 22)
            if type(port) is not int or not 1 <= port <= 65535:
                raise ContractError("invalid SSH port")
        namespace = (host, container, root)
        if namespace in roots:
            raise ContractError("targets cannot share a working directory")
        for other_host, other_container, other_root in roots:
            if (host, container) == (other_host, other_container):
                # POSIX comparison also works for identical Windows drive prefixes.
                a, b = root.replace("\\", "/"), other_root.replace("\\", "/")
                if a.startswith(b.rstrip("/") + "/") or b.startswith(a.rstrip("/") + "/"):
                    raise ContractError("target workspaces must not overlap")
        roots.add(namespace)
        cards = require(target, "cards", list)
        runtime = require(target, "runtime_device_ids", list)
        if (any(type(c) is not int or c < 0 for c in cards + runtime)
                or len(cards) != len(set(cards)) or len(runtime) != len(set(runtime)) or len(cards) != len(runtime)):
            raise ContractError("cards must map one-to-one to nonnegative runtime_device_ids")
        if fixture and cards:
            raise ContractError("CPU fixture cards must be empty")
        if not fixture:
            if not cards or host not in granted or not set(cards) <= granted[host] or set(cards) & used.get(host, set()):
                raise ContractError("target cards must be disjoint subsets of the granted host")
            used.setdefault(host, set()).update(cards)
        for name in require(target, "runtime_files", list):
            relative(name)
            if name.split("/")[0] not in {"source", "runtime"}:
                raise ContractError("target runtime_files must be under source/ or runtime/")
            if plan["implementation_kind"] == "compiled" and not name.startswith("runtime/"):
                raise ContractError("compiled target artifacts must be under runtime/")
        if not target["runtime_files"] or len(set(target["runtime_files"])) != len(target["runtime_files"]):
            raise ContractError("target.runtime_files must be nonempty and unique")
        if type(target.get("rank", index)) is not int or target.get("rank", index) != index:
            raise ContractError("target ranks must be contiguous in targets order")
        for module in require(target, "discovery_modules", list):
            if not isinstance(module, str) or not re.fullmatch(r"[A-Za-z_]\w*(\.[A-Za-z_]\w*)*", module):
                raise ContractError("invalid discovery module name")
        for path in require(target, "source_files", list):
            if not isinstance(path, str) or not path or "\0" in path:
                raise ContractError("discovery source_files must be explicit paths")
        source_map = target.get("source_map", {})
        if not isinstance(source_map, dict):
            raise ContractError("source_map must be an object")
        for name, path in source_map.items():
            if relative(name) not in plan["files"] or not isinstance(path, str) or not path or "\0" in path:
                raise ContractError("source_map must map declared source names to explicit target paths")
        for name in target.get("discovery_packages", []):
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
                raise ContractError("invalid discovery package name")
        expected = target.get("expected_identity", {})
        if not isinstance(expected, dict) or any(k not in {"observed_hostname", "python", "python_version", "platform", "modules", "source_files", "container_id", "package_versions", "environment"} for k in expected):
            raise ContractError("expected_identity must contain supported discovery identity fields")
        if not fixture and require_identity and any(not isinstance(expected.get(k), str) or not expected[k] for k in ("observed_hostname", "python")):
            raise ContractError("NPU targets require frozen expected_identity.observed_hostname and python from discovery")
        env = target.get("env", {})
        if not isinstance(env, dict) or any(not isinstance(k, str) or not isinstance(v, str) or not k
                                          or "=" in k or "\0" in k + v for k, v in env.items()):
            raise ContractError("target.env must be a string map")
        if "TUNER_DOMAIN_REAP_MARK" in env:
            raise ContractError("target.env cannot override resource ownership marker")
        if not fixture and ("MASTER_ADDR" in env or "MASTER_PORT" in env):
            address, port = env.get("MASTER_ADDR"), env.get("MASTER_PORT", "")
            if not port.isdecimal() or int(port) not in grant.get("service_ports", {}).get(address, []):
                raise ContractError("rendezvous MASTER_ADDR/MASTER_PORT must use a granted service port")
    if not fixture and used != granted:
        raise ContractError("multi-node target bindings must cover every granted host/card")
    for name in plan["files"]:
        relative(name)
    finite_number(plan.get("command_timeout_sec"), "command_timeout_sec", positive=True)


def rpc(context, plan, target, request, directory, *, cleanup=False):
    """Send a JSON request through stdin, without requiring a remote installation."""
    directory.mkdir(parents=True, exist_ok=True)
    bound_target = dict(target)
    if target["transport"] == "local" and not target.get("container_id"):
        bound_target["root"] = str(context.writable(target["root"]))
    request = {**request, "target": bound_target, "files": plan["files"],
               "owner": digest({"brief": context.brief, "target": target, "plan": plan_signature(plan)}),
               "kind": plan["implementation_kind"]}
    worker = Path(__file__).with_name("target_worker.py").read_text(encoding="utf-8")
    execution = Path(__file__).with_name("execution.py").read_text(encoding="utf-8")
    # Keep the uploaded worker independent of domain_agents and SDK packages.
    program = "import types\nrunner=types.ModuleType('runner')\nexec(" + repr(execution) + ",runner.__dict__)\n" + worker
    bootstrap = "import base64;exec(base64.b64decode(" + repr(base64.b64encode(program.encode()).decode()) + "))"
    command = [target["python"], "-B", "-c", bootstrap]
    if target.get("container_id"):
        command = ["docker", "exec", "-i", target["container_id"], *command]
    if target["transport"] == "ssh":
        connection = target["ssh"]
        command = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                   "-p", str(connection.get("port", 22)), "--", connection["destination"], shlex.join(command)]
    payload = directory / "request.json"
    atomic_json(payload, request)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env.pop("TUNER_DOMAIN_REAP_MARK", None)
    limit = 30 if cleanup else context.remaining()
    # The inner worker owns the experiment process group; allow time for its cleanup/receipt.
    outcome = run_command(command, cwd=context.workspace, log_path=directory / "transport.log",
                          stdin_path=payload, timeout_sec=min(limit, request.get("timeout", 10) + 15), env=env)
    response = None
    for line in (directory / "transport.log").read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("KERNEL_RPC "):
            response = json.loads(line[len("KERNEL_RPC "):])
    if not outcome["ok"] or not isinstance(response, dict) or response.get("owner") != request["owner"]:
        raise ContractError(f"{target['id']}: target outcome unknown; inspect {directory}; restore required")
    atomic_json(directory / "receipt.json", response)
    if not response.get("ok"):
        raise ContractError(f"{target['id']}: {response.get('error', 'target command failed')}")
    identity = response.get("identity", {}) if request["action"] == "export-source" else response
    if request["action"] in {"discover", "export-source"} and any(identity.get(k) != v for k, v in target.get("expected_identity", {}).items()):
        raise ContractError(f"{target['id']}: target interpreter/source identity differs from frozen binding")
    return response


def parallel(context, plan, request, directory, *, cleanup=False):
    """Await every target, including after a partial failure, before compensation."""
    results, errors = {}, {}
    with ThreadPoolExecutor(max_workers=len(plan["targets"])) as pool:
        pending = {t["id"]: pool.submit(rpc, context, plan, t, request, directory / t["id"], cleanup=cleanup)
                   for t in plan["targets"]}
        for key, future in pending.items():
            try:
                results[key] = future.result()
            except (ContractError, OSError, ValueError) as exc:
                errors[key] = str(exc)
    if errors:
        raise ContractError(json.dumps(errors, ensure_ascii=False))
    return results


def inspect_targets(context, plan):
    validate_targets(context, plan, require_identity=False)
    directory = context.evidence / "target-discovery" / str(time.time_ns())
    response = parallel(context, plan, {"action": "discover"}, directory)
    report = {"topology": context.brief["identity"]["hardware"]["topology"],
              "plan_sha256": plan_signature(plan), "targets": response}
    atomic_json(directory / "manifest.json", report)
    return report


def fetch_source(context, plan, target_id):
    """Export original target source to evidence, never overwrite the candidate."""
    validate_targets(context, plan, require_identity=False)
    matches = [t for t in plan["targets"] if t["id"] == target_id]
    if len(matches) != 1 or not matches[0].get("source_map"):
        raise ContractError("fetch-source requires a bound target and nonempty source_map")
    target = matches[0]
    directory = context.writable(context.scratch / "target-source" / (target_id + "-" + str(time.time_ns())))
    response = rpc(context, plan, target, {"action": "export-source"}, directory)
    import hashlib
    for name, data in response["source"].items():
        if name not in target["source_map"]:
            raise ContractError("export contains an undeclared source")
        raw = base64.b64decode(data["content"], validate=True)
        if hashlib.sha256(raw).hexdigest() != data["sha256"]:
            raise ContractError("export source fingerprint mismatch")
        path = context.writable(directory / "files" / relative(name))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    if set(response["source"]) != set(target["source_map"]):
        raise ContractError("export is missing declared source files")
    result = {"target_id": target_id, "directory": str(directory / "files"),
              "files": {k: v["sha256"] for k, v in response["source"].items()}, "identity": response["identity"]}
    atomic_json(directory / "manifest.json", result)
    return result
