"""Durable multi-service lifecycle with SSH/Docker transport and compensation."""

from __future__ import annotations

import concurrent.futures
import json
import os
import shlex
import subprocess
import time
import threading
import uuid
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from .plan import PlanError, fingerprint, layers, validate_plan


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def host_command(node, command):
    if node["transport"] == "ssh":
        connection = node.get("ssh", {})
        return ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
                "-p", str(connection.get("port", 22)), "--", connection.get("destination", node["host"]), shlex.join(command)]
    return command


def run(argv, *, payload=None, timeout=30):
    env = dict(os.environ)
    env.pop("TUNER_DOMAIN_REAP_MARK", None)
    try:
        result = subprocess.run(argv, input=payload, capture_output=True, text=True, encoding="utf-8",
                                errors="replace", timeout=timeout, env=env)
    except (OSError, subprocess.SubprocessError) as exc:
        raise PlanError(f"transport outcome unknown: {exc}") from exc
    if result.returncode:
        raise PlanError(f"transport failed ({result.returncode}): {result.stderr[-4000:]}")
    return result.stdout


def serialized(method):
    @wraps(method)
    def invoke(self, *args, **kwargs):
        with self._thread_lock:
            with self._lock():
                return method(self, *args, **kwargs)
    return invoke


class DeploymentManager:
    def __init__(self, directory, *, transport=None, clock=time.time, sleep=time.sleep, payloads=None):
        self.directory = Path(directory)
        self.state_path = self.directory / "service.json"
        self.transport = transport or self._rpc
        self.payloads = payloads or {}
        self.clock, self.sleep = clock, sleep
        self._lock_depth = 0
        self._thread_lock = threading.RLock()

    @contextmanager
    def exclusive(self):
        """Own the registry across several lifecycle operations (e.g. a trial)."""
        with self._thread_lock:
            with self._lock():
                yield self

    @contextmanager
    def _lock(self):
        # Serialize controllers as well as status writes; a late status receipt
        # must never overwrite a concurrent stop or a new session's registry.
        if self._lock_depth:
            yield
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory / "lifecycle.lock").open("a+b") as stream:
            stream.seek(0)
            stream.write(b"0")
            stream.flush()
            stream.seek(0)
            try:
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise PlanError("deployment lifecycle is busy; retry after current operation") from exc
            self._lock_depth = 1
            try:
                yield
            finally:
                self._lock_depth = 0
                if os.name == "nt":
                    stream.seek(0)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    def _rpc(self, node, request):
        source = Path(__file__).with_name("worker.py").read_text(encoding="utf-8")
        bootstrap = ("import json,sys; p=json.load(sys.stdin); "
                     "exec(compile(p['worker'],'<model-service-worker>','exec')); "
                     "\ntry:\n r={'ok':True,'result':main(p['request'],p['worker'])}"
                     "\nexcept Exception as e:\n r={'ok':False,'error':str(e)}"
                     "\nprint('MODEL_SERVICE_RPC '+json.dumps(r,allow_nan=False))")
        command = [node["python"], "-B", "-c", bootstrap]
        if node.get("container"):
            container = node["container"]
            if not container.get("id"):
                raise PlanError("container must be resolved to an immutable ID before execution")
            command = ["docker", "exec", "-i", container["id"], *command]
        output = run(host_command(node, command), payload=json.dumps({"worker": source, "request": request}),
                     timeout=request.get("timeout", 20) + 15)
        for line in reversed(output.splitlines()):
            if line.startswith("MODEL_SERVICE_RPC "):
                response = json.loads(line[len("MODEL_SERVICE_RPC "):])
                if response.get("ok"):
                    return response["result"]
                raise PlanError(response.get("error", "remote operation failed"))
        raise PlanError("target returned no service receipt; outcome unknown")

    def bind(self, value, grant=None):
        plan = validate_plan(value, grant)
        for node in plan["nodes"]:
            container = node.get("container")
            if not container:
                continue
            reference = container.get("id") or container["name"]
            response = run(host_command(node, ["docker", "inspect", "--type", "container", reference]))
            info = json.loads(response)[0]
            if not info["State"]["Running"] or not info["Id"]:
                raise PlanError(f"{node['id']}: container is not running")
            if container.get("id") and info["Id"] != container["id"]:
                raise PlanError("Docker container identity changed")
            network = info.get("HostConfig", {}).get("NetworkMode")
            if network != "host":
                published = info.get("NetworkSettings", {}).get("Ports", {})
                for value in node["ports"]:
                    if not any(str(binding.get("HostPort")) == str(value) for binding in published.get(str(value) + "/tcp", []) or []):
                        raise PlanError(f"{node['id']}: port {value} must be published unchanged or use host networking")
            container["id"] = info["Id"]
            container["image"] = info.get("Config", {}).get("Image", "unknown")
        return validate_plan(plan, grant)

    def read(self):
        if not self.state_path.exists():
            return None
        return json.loads(self.state_path.read_text(encoding="utf-8"))

    def _nodes(self, plan):
        return {node["id"]: node for node in plan["nodes"]}

    def probe(self, value):
        plan = self.bind(value)
        results = self._parallel(plan["nodes"], lambda node: self.transport(node, {
            "action": "probe", "node": node, "env": {**node.get("env", {}),
            "ASCEND_RT_VISIBLE_DEVICES": ",".join(map(str, node["runtime_device_ids"])),
            "NPU_VISIBLE_DEVICES": ",".join(map(str, node["cards"]))}}))
        save(self.directory / "preflight.json", {"deployment": plan, "nodes": results})
        return {"deployment": plan, "nodes": results}

    def _parallel(self, items, action):
        results, errors = {}, {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(items), 32) or 1) as pool:
            futures = {item["id"]: pool.submit(action, item) for item in items}
            for key, future in futures.items():
                try:
                    results[key] = future.result()
                except Exception as exc:
                    errors[key] = str(exc)
        if errors:
            raise PlanError(json.dumps({"errors": errors, "receipts": results}))
        return results

    def _request(self, state, service, action):
        node = self._nodes(state["deployment"])[service["node"]]
        mapping = dict(zip(node["cards"], node["runtime_device_ids"]))
        env = {**node.get("env", {}), **service.get("env", {}),
               "ASCEND_RT_VISIBLE_DEVICES": ",".join(str(mapping[c]) for c in service["cards"]),
               "NPU_VISIBLE_DEVICES": ",".join(map(str, service["cards"]))}
        root = node["workspace"].rstrip("/") + "/" + state["session_id"] + "/" + service["id"]
        request = {"action": action, "root": root, "token": state["session_id"] + ":" + service["id"],
                   "env": env, "timeout": 40 if action == "stop" else 20, "readiness": service["readiness"]}
        if action == "start":
            request["remaining_seconds"] = max(0, state["deadline_epoch"] - self.clock())
            request["spec"] = {"argv": service["argv"], "cwd": service.get("cwd"),
                               "deadline": state["deadline_epoch"], "stop_grace": 30}
            if service["id"] in self.payloads:
                request["payload_files"] = self.payloads[service["id"]]
        return self.transport(node, request)

    @serialized
    def start(self, value, *, grant=None, deadline_epoch=None):
        source = validate_plan(value, grant)
        previous = self.read()
        if previous and previous["state"] != "stopped":
            if previous["plan_sha256"] != fingerprint(source):
                raise PlanError("another deployment is registered; stop it before changing implementation")
            result = self.status(health=True)
            if result["state"] == "ready" and self.clock() < previous["deadline_epoch"]:
                return result
            raise PlanError("registered deployment is partial/unknown; stop and verify it before restarting")
        plan = self.bind(source, grant)
        now = self.clock()
        deadline = min(now + plan["lease_seconds"], deadline_epoch or float("inf"))
        if deadline <= now:
            raise PlanError("deployment lease expired")
        state = {"schema_version": "model-service-v1", "session_id": uuid.uuid4().hex,
                 "state": "starting", "plan_sha256": fingerprint(source), "deployment": plan,
                 "started_epoch": now, "deadline_epoch": deadline, "attempted": [], "receipts": {}}
        save(self.state_path, state)
        services = {s["id"]: s for s in plan["services"]}
        try:
            for layer in layers(plan):
                state["attempted"].extend(layer)
                save(self.state_path, state)  # Persist intent before remote side effects.
                receipts = self._parallel([services[key] for key in layer], lambda service: self._request(state, service, "start"))
                state["receipts"].update(receipts)
                save(self.state_path, state)
                until = min(deadline, self.clock() + plan.get("health_timeout_seconds", 900))
                while True:
                    receipts = self._parallel([services[key] for key in layer], lambda service: self._request(state, service, "health"))
                    state["receipts"].update(receipts)
                    save(self.state_path, state)
                    if all(r.get("ready") and r.get("state") == "running" for r in receipts.values()):
                        break
                    if any(r.get("state") in {"stopped", "unknown"} for r in receipts.values()) or self.clock() >= until:
                        raise PlanError("deployment readiness failed or timed out")
                    self.sleep(min(1, max(0.01, until - self.clock())))
            # Verify all dependencies are still alive after the final layer starts.
            result = self.status(health=True)
            if result["state"] != "ready":
                raise PlanError("a dependency became unhealthy during deployment")
            return result
        except BaseException as exc:
            state = self.read()
            state["error"] = str(exc)
            save(self.state_path, state)
            try:
                self.stop()
            except Exception as cleanup:
                state = self.read()
                state["cleanup_error"] = str(cleanup)
                save(self.state_path, state)
            raise

    @serialized
    def status(self, *, health=False):
        state = self.read()
        if state is None or state["state"] == "stopped":
            return state or {"state": "stopped"}
        services = [s for s in state["deployment"]["services"] if s["id"] in state["attempted"]]
        try:
            receipts = self._parallel(services, lambda service: self._request(state, service, "health" if health else "status"))
            state["receipts"].update(receipts)
            all_started = len(services) == len(state["deployment"]["services"])
            alive = all(r.get("state") == "running" for r in receipts.values())
            # 全服务都已确认停止时如实报 stopped：否则让渡前的「服务是否已释放」
            # 检查只能读到 unknown，把正常收尾误判成停不掉
            stopped = bool(receipts) and all(r.get("state") == "stopped" for r in receipts.values())
            state["state"] = (
                "ready" if all_started and alive and health and all(r.get("ready") for r in receipts.values())
                else "running" if all_started and alive
                else "stopped" if stopped
                else "unknown"
            )
        except Exception as exc:
            state.update(state="unknown", status_error=str(exc))
        save(self.state_path, state)
        return state

    @serialized
    def stop(self):
        state = self.read()
        if state is None or state["state"] == "stopped":
            return state or {"state": "stopped"}
        plan, errors = state["deployment"], {}
        services = {s["id"]: s for s in plan["services"]}
        state["state"] = "stopping"
        save(self.state_path, state)
        for layer in reversed(layers(plan)):
            for key in layer:
                if key not in state["attempted"]:
                    continue
                try:
                    receipt = self._request(state, services[key], "stop")
                    state["receipts"][key] = receipt
                    if receipt.get("state") != "stopped":
                        errors[key] = "termination not confirmed"
                except Exception as exc:
                    errors[key] = str(exc)
                save(self.state_path, state)
        state["state"] = "unknown" if errors else "stopped"
        state["stop_errors"] = errors
        save(self.state_path, state)
        if errors:
            raise PlanError("partial service cleanup: " + json.dumps(errors))
        return state

    @serialized
    def smoke(self, *, max_tokens=1):
        state = self.status(health=True)
        if state["state"] != "ready":
            raise PlanError("all deployment services must be ready before smoke")
        endpoint = state["deployment"]["endpoint"]
        payload = {"model": endpoint["model"], "messages": [{"role": "user", "content": "Hello"}], "max_tokens": max_tokens, "temperature": 0}
        request = Request(f"http://{endpoint['host']}:{endpoint['port']}/v1/chat/completions",
                          data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        with build_opener(ProxyHandler({})).open(request, timeout=60) as response:
            result = json.load(response)
        if not result.get("choices"):
            raise PlanError("smoke returned no completion choices")
        save(self.directory / "smoke.json", {"session_id": state["session_id"], "endpoint": endpoint, "result": result})
        return result


def cleanup_workspace(workspace, run_root=None):
    """Stop the legacy deployment and the services identified by this workspace's AISBench dispatches."""
    from .aisbench_cleanup import read_record, release_deployments

    workspace = Path(workspace).resolve()
    run_root = Path(run_root).resolve() if run_root is not None else workspace
    if not workspace.is_relative_to(run_root):
        raise PlanError("service workspace escapes run root")
    registry = workspace / "evidence/model-service"
    errors = []
    snapshot = None
    try:
        if registry.resolve() != registry:
            raise PlanError("domain service registry contains a symlink")
        record = read_record(registry / "service.json")
        if record is not None:
            if record.get("schema_version") == "1.0" and record.get("ownership") == "owned":
                snapshot = record  # Historical Kernel copied the AISBench receipt here.
            elif isinstance(record.get("state"), str):
                DeploymentManager(registry).stop()
            else:
                raise PlanError("unrecognized domain service registry format")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        errors.append(PlanError(f"Legacy service cleanup: {exc}"))
    try:
        stopped = release_deployments(workspace, run_root, snapshot)
    except PlanError as exc:
        errors.insert(0, exc)
    if errors:
        raise errors[0]
    return {"stopped": True, "aisbench_tasks": stopped}
