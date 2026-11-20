"""Uploaded stdlib-only worker. ``runner`` is injected by the Kernel transport."""

import base64
import hashlib
import importlib.util
import importlib.metadata
import json
import os
import platform
import socket
import signal
import sys
from pathlib import Path

# Supplied by the uploaded bootstrap, rather than an installed project package.
runner = globals().get("runner")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def inside(root, name):
    path = root / name
    if not path.resolve().is_relative_to(root.resolve()) or path.is_symlink():
        raise ValueError("target path escapes owned workspace or is a symlink: " + name)
    # Disallow symlinks even when they happen to point inside the workspace.
    if any(parent.is_symlink() for parent in (path, *path.parents) if parent != root.parent):
        raise ValueError("target paths must not contain symlinks")
    return path


def manifest(root, names, required=False):
    result = {}
    for name in names:
        path = inside(root, name)
        if path.is_file():
            result[str(path)] = sha(path.read_bytes())
        elif required:
            raise ValueError("missing runtime file: " + str(path))
    return result


def source_manifest(root, names):
    source = inside(root, "source")
    actual = {p.relative_to(source).as_posix() for p in source.rglob("*") if p.is_file()}
    if not actual <= set(names):
        raise ValueError("source tree contains undeclared files")
    return {name: sha(inside(source, name).read_bytes()) for name in names if inside(source, name).is_file()}


def blob(data):
    raw = base64.b64decode(data["content"], validate=True)
    if sha(raw) != data["sha256"]:
        raise ValueError("payload fingerprint mismatch")
    return raw


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".kernel-tmp")
    if temporary.exists():
        raise ValueError("stale temporary file: " + str(temporary))
    with temporary.open("xb") as stream:
        stream.write(data)
    temporary.replace(path)


def inventory(request):
    target = request["target"]
    modules = {}
    for name in target.get("discovery_modules", []):
        spec = importlib.util.find_spec(name)
        origin = spec.origin if spec else None
        modules[name] = {"origin": origin, "sha256": sha(Path(origin).read_bytes())
                         if origin and Path(origin).is_file() else None}
    files = {}
    for name in target.get("source_files", []):
        path = Path(name).resolve()
        files[str(path)] = sha(path.read_bytes())
    return {"observed_hostname": socket.gethostname(), "python": sys.executable,
            "python_version": sys.version, "platform": platform.platform(),
            "modules": modules, "source_files": files, "container_id": target.get("container_id"),
            "package_versions": {name: importlib.metadata.version(name) for name in target.get("discovery_packages", [])},
            "environment": {name: os.environ.get(name) for name in
                            ("ASCEND_HOME_PATH", "ASCEND_OPP_PATH", "ASCEND_CUSTOM_OPP_PATH", "SOC_VERSION")}}


def execute(request):
    target = request["target"]
    os.environ.update(target.get("env", {}))
    os.environ.pop("TUNER_DOMAIN_REAP_MARK", None)
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(map(str, target["runtime_device_ids"]))
    os.environ["NPU_VISIBLE_DEVICES"] = ",".join(map(str, target["cards"]))
    if not target["cards"]:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if request["action"] == "discover":
        return inventory(request)
    if request["action"] == "export-source":
        return {"identity": inventory(request), "source": {name: {
            "sha256": sha(Path(path).read_bytes()),
            "content": base64.b64encode(Path(path).read_bytes()).decode()}
            for name, path in request["target"]["source_map"].items()}}
    expected = target.get("expected_identity", {})
    actual = {"observed_hostname": socket.gethostname(), "python": sys.executable}
    if any(actual[key] != expected[key] for key in actual if key in expected):
        raise ValueError("target hostname/interpreter differs from frozen identity")
    root = Path(target["root"]).absolute()
    if any(p.is_symlink() for p in (root, *root.parents)):
        raise ValueError("workspace root contains symlinks")
    marker = root / ".kernel-owner.json"
    root.mkdir(parents=True, exist_ok=True)
    if not marker.exists():
        if request["action"] != "deploy" or any(root.iterdir()):
            raise ValueError("target root must be empty on first deployment")
        with marker.open("x", encoding="utf-8") as stream:
            json.dump({"owner": request["owner"]}, stream)
    if json.loads(marker.read_text(encoding="utf-8")) != {"owner": request["owner"]}:
        raise ValueError("target workspace belongs to another plan/invocation")
    lock = root / ".kernel-lock"
    with lock.open("x") as stream:
        stream.write(str(os.getpid()))
    try:
        return operation(request, root)
    finally:
        lock.unlink()


def operation(request, root):
    names, target, action = request["files"], request["target"], request["action"]
    if action == "deploy":
        incoming = request["source"]
        if not set(incoming) <= set(names):
            raise ValueError("undeclared source in payload")
        decoded = {name: blob(data) for name, data in incoming.items()}
        # Check the previous tree before modifying anything.
        source_manifest(root, names)
        for name in names:
            path = inside(root, "source/" + name)
            if name in decoded:
                write(path, decoded[name])
            elif path.is_file():
                path.unlink()
        reference = blob(request["reference"])
        write(inside(root, "reference"), reference)
        if request.get("baseline_source_files") is not None:
            write(inside(root, "baseline/source.json"), json.dumps(request["baseline_source_files"]).encode())
        return {"source_files": source_manifest(root, names)}
    if action == "restore":
        saved = request["snapshot"]
        if not set(saved) <= set(target["runtime_files"]):
            raise ValueError("restore snapshot exceeds runtime allowlist")
        decoded = {name: blob(data) for name, data in saved.items()}
        for name, data in decoded.items():
            write(inside(root, name), data)
        return {"runtime_files": manifest(root, target["runtime_files"], True)}
    if action in {"inspect", "snapshot"}:
        runtime = manifest(root, target["runtime_files"], True)
        response = {"source_files": source_manifest(root, names), "runtime_files": runtime}
        if action == "snapshot":
            response["snapshot"] = {name: {"sha256": runtime[str(inside(root, name))],
                "content": base64.b64encode(inside(root, name).read_bytes()).decode()}
                for name in target["runtime_files"]}
            if request.get("freeze_baseline"):
                if inside(root, "baseline/frozen.json").exists():
                    raise ValueError("baseline artifacts already frozen")
                for name in response["source_files"]:
                    write(inside(root, "baseline/files/" + name), inside(root, "source/" + name).read_bytes())
                for name in target["runtime_files"]:
                    write(inside(root, "baseline/artifacts/" + name), inside(root, name).read_bytes())
                write(inside(root, "baseline/frozen.json"), json.dumps({
                    "source_files": response["source_files"], "runtime_files": runtime}).encode())
        return response
    if action != "stage":
        raise ValueError("unknown worker action")
    stage, label = request["stage"], request["label"]
    if stage not in {"build", "effective", "align", "accuracy", "perf"}:
        raise ValueError("unknown stage")
    directory = inside(root, "runs/" + label)
    directory.mkdir(parents=True, exist_ok=True)
    output = inside(root, "runs/" + label + "/" + stage + ".json")
    if output.exists():
        raise ValueError("stale stage output; labels cannot be reused")
    substitutions = {"{source_dir}": str(root / "source"), "{workspace}": str(root),
                     "{runtime_dir}": str(root / "runtime"), "{result_path}": str(output),
                     "{baseline_dir}": str(root / "baseline"), "{reference_file}": str(root / "reference"),
                     "{python}": target["python"], "{rank}": str(request["rank"]),
                     "{world_size}": str(request["world_size"]), "{target_id}": target["id"]}
    argv = []
    for argument in request["argv"]:
        for token, value in substitutions.items():
            argument = argument.replace(token, value)
        argv.append(argument)
    env = {**os.environ, **target.get("env", {}), "PYTHONDONTWRITEBYTECODE": "1",
           "ASCEND_RT_VISIBLE_DEVICES": ",".join(map(str, target["runtime_device_ids"])),
           "NPU_VISIBLE_DEVICES": ",".join(map(str, target["cards"])),
           "RANK": str(request["rank"]), "WORLD_SIZE": str(request["world_size"]),
           "KERNEL_TARGET_ID": target["id"], "KERNEL_RUN_ID": request["run_id"],
           "KERNEL_BASELINE_DIR": str(root / "baseline"), "KERNEL_REFERENCE_FILE": str(root / "reference"),
           "KERNEL_RUNTIME_DIR": str(root / "runtime"),
           "TRITON_CACHE_DIR": str(root / "cache/triton")}
    if not target["cards"]:
        env["CUDA_VISIBLE_DEVICES"] = ""
    env.pop("TUNER_DOMAIN_REAP_MARK", None)
    before = source_manifest(root, names)
    (root / "runtime").mkdir(exist_ok=True)
    outcome = runner.run_command(argv, cwd=root / "source", log_path=directory / (stage + ".log"),
                                 timeout_sec=request["timeout"], env=env)
    log = (directory / (stage + ".log")).read_text(encoding="utf-8", errors="replace")
    if not outcome["ok"]:
        raise ValueError("stage failed: " + json.dumps(outcome) + "\n" + log[-16000:])
    if source_manifest(root, names) != before:
        raise ValueError("source changed during target stage")
    report = json.loads(output.read_text(encoding="utf-8"))
    return {"report": report, "source_files": before,
            "runtime_files": manifest(root, target["runtime_files"], True), "outcome": outcome,
            "log": log, "run_id": env["KERNEL_RUN_ID"],
            "observed_hostname": socket.gethostname(), "python": sys.executable}


if __name__ == "__main__":
    def interrupted(signum, frame):
        # Raise through run_command so it terminates its owned child process tree.
        raise KeyboardInterrupt("target worker interrupted by signal " + str(signum))

    for signum in (signal.SIGTERM, getattr(signal, "SIGHUP", signal.SIGTERM)):
        signal.signal(signum, interrupted)
    request = json.load(sys.stdin)
    try:
        result = {"ok": True, **execute(request)}
    except Exception as exc:
        result = {"ok": False, "error": type(exc).__name__ + ": " + str(exc)}
    print("KERNEL_RPC " + json.dumps({**result, "owner": request["owner"]}, allow_nan=False))
