"""Uploaded stdlib-only Linux service worker and process supervisor."""

import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def identity(pid):
    try:
        # comm may contain spaces and parentheses; fields after final ')' start at state.
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        if fields[0] == "Z":
            return None
        return fields[19]
    except (OSError, IndexError):
        return None


def group_alive(pgid):
    for path in Path("/proc").iterdir():
        if not path.name.isdecimal():
            continue
        try:
            fields = (path / "stat").read_text().rsplit(")", 1)[1].split()
            if fields[0] != "Z" and int(fields[2]) == pgid:
                return True
        except (OSError, ValueError, IndexError):
            pass
    return False


def stop_group(process, grace):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    until = time.monotonic() + grace
    while time.monotonic() < until and group_alive(process.pid):
        time.sleep(0.1)
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=5)
    return not group_alive(process.pid)


def supervise(root, spec):
    state = {"token": spec["token"], "supervisor_pid": os.getpid(),
             "supervisor_start": identity(os.getpid()), "state": "starting", "deadline": spec["deadline"],
             "hostname": socket.gethostname(), "pid_namespace": os.readlink("/proc/self/ns/pid")}
    stopping = False

    def interrupted(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    child = None
    try:
        # Existing stop request can arrive before the RPC obtains a start receipt.
        if (root / "stop.json").exists():
            state["state"] = "stopped"
            save(root / "state.json", state)
            return
        with (root / "service.log").open("ab") as log:
            child = subprocess.Popen(spec["argv"], cwd=spec.get("cwd"), env=spec["env"],
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        state.update(state="running", pid=child.pid, pgid=child.pid, start=identity(child.pid))
        save(root / "state.json", state)
        while not stopping and child.poll() is None:
            if (root / "stop.json").exists():
                command = json.loads((root / "stop.json").read_text())
                if command.get("token") == spec["token"]:
                    break
            time.sleep(0.2)
        state["returncode"] = child.poll()
    except Exception as exc:
        state["error"] = str(exc)
    finally:
        clean = True
        if child is not None:
            try:
                clean = stop_group(child, min(spec.get("stop_grace", 30), 30))
            except Exception as exc:
                clean = False
                state["cleanup_error"] = str(exc)
        state["state"] = "stopped" if clean else "unknown"
        state["ended_epoch"] = time.time()
        save(root / "state.json", state)


def owned_root(request):
    root = Path(request["root"])
    if any(p.is_symlink() for p in (root, *root.parents)):
        raise ValueError("service workspace contains symlinks")
    root.mkdir(parents=True, exist_ok=True)
    marker = root / "owner.json"
    if not marker.exists():
        if request["action"] not in {"start", "stop"} or any(root.iterdir()):
            raise ValueError("unowned or nonempty service directory")
        with marker.open("x") as stream:
            json.dump({"token": request["token"]}, stream)
    if json.loads(marker.read_text()) != {"token": request["token"]}:
        raise ValueError("service workspace ownership mismatch")
    return root


def _normalize_stop(root, state: dict) -> dict:
    """Confirm an unknown stop only when the entire owned process group is gone."""
    if state.get("state") != "unknown":
        return state
    pgid = state.get("pgid")
    if not isinstance(pgid, int) or isinstance(pgid, bool) or pgid <= 0:
        return state
    try:
        # Signal 0 performs an existence check without sending a signal.
        # A live child keeps the process group alive after its leader exits.
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return {**state, "state": "stopped", "reason": "process group exited"}
    except OSError:
        # Permission and other probe failures are not evidence of cleanup.
        pass
    return state


def status(root):
    path = root / "state.json"
    if not path.exists():
        return {"state": "unknown", "reason": "no supervisor receipt"}
    state = json.loads(path.read_text())
    if state["state"] == "running":
        supervisor = identity(state["supervisor_pid"])
        if supervisor != state["supervisor_start"] or identity(state["pid"]) != state["start"]:
            # Allow the supervisor to flush final state; never signal a reused PID.
            return {**state, "state": "unknown", "reason": "supervisor/child identity no longer matches"}
    state["log_tail"] = ""
    if (root / "service.log").exists():
        with (root / "service.log").open("rb") as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell() - 16000))
            state["log_tail"] = stream.read().decode(errors="replace")
    return state


def ready(spec, env):
    kind = spec["kind"]
    try:
        if kind == "http":
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(spec["url"], timeout=3) as response:
                body = response.read(1024 * 1024)
                if response.status != 200:
                    return False
                if spec.get("model"):
                    result = json.loads(body)
                    return spec["model"] in [row.get("id") for row in result.get("data", [])]
                return True
        if kind == "tcp":
            with socket.create_connection((spec["host"], spec["port"]), timeout=3):
                return True
        if kind == "command":
            process = subprocess.Popen(spec["argv"], env=env, stdout=subprocess.DEVNULL,
                                       stderr=subprocess.DEVNULL, start_new_session=True)
            try:
                return process.wait(timeout=5) == 0
            finally:
                stop_group(process, 0)
        return kind == "process"
    except Exception:
        return False


def _probe_peer(peer, ping_bin):
    """Check L3/TCP reachability from this node to a peer node."""
    host = str(peer.get("host") or "").strip()
    port = peer.get("port")
    if not host:
        return {"host": host, "reachable": False, "method": "none", "error": "empty host"}
    ping_error = None
    if ping_bin:
        try:
            proc = subprocess.run(
                [ping_bin, "-c", "1", "-W", "2", "--", host],
                capture_output=True, text=True, timeout=4,
            )
            if proc.returncode == 0:
                return {"host": host, "reachable": True, "method": "ping"}
            detail = (proc.stderr or proc.stdout or "").strip().splitlines()
            ping_error = detail[-1][:200] if detail else f"ping exited {proc.returncode}"
        except (OSError, subprocess.SubprocessError) as exc:
            ping_error = str(exc)
    if isinstance(port, int) and not isinstance(port, bool) and 1 <= port <= 65535:
        try:
            with socket.create_connection((host, port), timeout=2):
                return {"host": host, "reachable": True, "method": "tcp"}
        except ConnectionRefusedError:
            # A TCP RST proves the peer host is reachable at the IP/routing layer.
            return {"host": host, "reachable": True, "method": "tcp"}
        except OSError as exc:
            error = f"{ping_error}; tcp: {exc}" if ping_error else str(exc)
            return {"host": host, "reachable": False, "method": "tcp", "error": error}
    if ping_error is not None:
        return {"host": host, "reachable": False, "method": "ping", "error": ping_error}
    return {"host": host, "reachable": None, "method": "none", "error": "ping not installed and no probe port"}


def _probe_peers(peers):
    if not peers:
        return {}
    import concurrent.futures
    import shutil
    ping_bin = shutil.which("ping")
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(peers), 16) or 1) as pool:
        futures = {peer["id"]: pool.submit(_probe_peer, peer, ping_bin) for peer in peers if peer.get("id")}
        for peer_id, future in futures.items():
            try:
                results[peer_id] = future.result()
            except Exception as exc:
                results[peer_id] = {"host": "", "reachable": False, "method": "error", "error": str(exc)}
    return results


def probe(request):
    import importlib.metadata
    import importlib.util
    import shutil
    node = request["node"]
    versions = {}
    for package, key in (("vllm", "vllm_version"), ("vllm-ascend", "vllm_ascend_version"),
                         ("torch-npu", "torch_npu_version")):
        try:
            versions[key] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    cann = os.environ.get("ASCEND_HOME_PATH")
    if cann:
        versions["cann_path"] = cann
        for relative in ("version.cfg", "version.info", "compiler/version.info"):
            file = Path(cann) / relative
            if file.is_file():
                for line in file.read_text(errors="replace").splitlines():
                    if line.lower().startswith(("version=", "version:")):
                        versions["cann_version"] = line[8:].strip()
                        break
    missing = [tool for tool in node.get("tools", ["vllm", "npu-smi"] if node["cards"] else []) if shutil.which(tool) is None]
    ports = {}
    for value in node["ports"]:
        with socket.socket() as sock:
            # 与 tuner.executors.probe.port_bind_available 同一判据：只问「服务能否
            # 绑定」，不把 TIME_WAIT 残留（如 KV 端口刚停服后的收尾连接）当成他人占用——
            # 不然停服后紧接着进 FINAL_BENCH 时，五查会把自家刚释放的端口误判为外部抢占。
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("0.0.0.0", value))
                ports[str(value)] = True
            except OSError:
                ports[str(value)] = False
    model = node.get("model_path")
    try:
        npu_available = importlib.util.find_spec("torch_npu") is not None
    except (ImportError, ValueError):
        npu_available = False
    smi = ""
    if shutil.which("npu-smi"):
        try:
            smi = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, timeout=10).stdout
        except subprocess.SubprocessError:
            pass
    peer_connectivity = _probe_peers(request.get("peers") or [])
    return {"hostname": socket.gethostname(), "python": sys.executable, "versions": versions,
            "model_path_exists": bool(model and Path(model).is_dir()), "tools_missing": missing,
            "ports": ports, "torch_npu_available": npu_available, "npu_smi": smi,
            "pid_namespace": os.readlink("/proc/self/ns/pid"),
            "peer_connectivity": peer_connectivity}


def main(request, worker_source):
    if sys.platform != "linux":
        raise ValueError("model service targets require Linux process namespaces")
    env = {**os.environ, **request.get("env", {})}
    env.pop("TUNER_DOMAIN_REAP_MARK", None)
    os.environ.update(env)
    os.environ.pop("TUNER_DOMAIN_REAP_MARK", None)
    if request["action"] == "probe":
        return probe(request)
    root = owned_root(request)
    if request["action"] == "start":
        if (root / "stop.json").exists():
            return {"state": "stopped", "reason": "cancelled before start"}
        lock = root / "start.lock"
        with lock.open("x"):
            pass
        spec = {**request["spec"], "token": request["token"], "env": env}
        if request.get("payload_files"):
            try:
                staging = root / "payload"
                staging.mkdir(exist_ok=False)
                for name, content in request["payload_files"].items():
                    if Path(name).name != name or name in {".", ".."} or "\\" in name:
                        raise ValueError("invalid service payload filename")
                    with (staging / name).open("xb") as stream:
                        stream.write(content.encode("utf-8"))
                spec["cwd"] = str(staging)
            except Exception:
                # No supervisor has started; allow compensation to prove absence.
                save(root / "state.json", {"state": "stopped", "reason": "payload staging failed"})
                raise
        spec["deadline"] = None
        save(root / "spec.json", spec)
        (root / "supervisor.py").write_text(worker_source)
        with (root / "supervisor.log").open("ab") as log:
            subprocess.Popen([sys.executable, "-B", str(root / "supervisor.py"), "supervise", str(root)],
                             stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                             start_new_session=True, env=env)
        until = time.monotonic() + 5
        while not (root / "state.json").exists() and time.monotonic() < until:
            time.sleep(0.05)
        return status(root)
    if request["action"] == "stop":
        save(root / "stop.json", {"token": request["token"]})
        if not (root / "start.lock").exists():
            return {"state": "stopped", "reason": "cancelled before start"}
        until = time.monotonic() + request.get("timeout", 20)
        while time.monotonic() < until:
            result = status(root)
            if result["state"] == "stopped":
                return result
            time.sleep(0.1)
        result = _normalize_stop(root, status(root))
        if result.get("state") == "stopped":
            return result
        # Controller-side fallback stop: the supervisor may be gone (or wedged)
        # without ever having confirmed the kill — e.g. the owning agent was
        # SIGKILLed mid-start and nobody is left to honour the stop note.
        # stop_group() reaps the recorded process group itself (TERM→grace→
        # KILL→group_alive), so a live orphan cannot survive this branch, and
        # the receipt carries the evidence either way ("verified").
        pgid = result.get("pgid")
        if isinstance(pgid, int) and not isinstance(pgid, bool) and pgid > 0:
            class _Group:
                """stop_group 只消费 .pid(killpg/轮询都以进程组为单位);无
                Popen.wait 可调——占位,异常被外层 except 吃进回执。"""
                pid = pgid

                def wait(self, timeout=None):
                    raise ProcessLookupError(pgid)

            try:
                verified = stop_group(_Group(), 10)
            except Exception as exc:
                return {**result, "state": "unknown", "verified": False,
                        "verified_error": f"{type(exc).__name__}: {exc}"}
            return {**result, "state": "stopped" if verified else "unknown",
                    "verified": bool(verified)}
        return {**result, "verified": False}
    result = status(root)
    if request["action"] == "health":
        result["ready"] = result["state"] == "running" and ready(request["readiness"], env)
        return result
    return _normalize_stop(root, result)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "supervise":
    root = Path(sys.argv[2])
    supervise(root, json.loads((root / "spec.json").read_text()))
