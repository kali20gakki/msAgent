"""Record leased PD placements and clean interrupted launches with the PD plugin."""

from __future__ import annotations

import json
import os
import shlex
import sys
from pathlib import Path


def record_placement(path, simulator, ports):
    """Persist the actual, already validated placement before remote launch."""
    path = Path(path)
    if path.is_symlink():
        raise ValueError("PD resource record cannot be a symbolic link")
    nodes = []
    for node in simulator._all_nodes():
        config = node.model_dump(mode="json")
        nodes.append({"config": config, "ports": sorted(port for host, port in ports if host == node.ssh_ip)})
    if not nodes:
        raise ValueError("PD placement has no nodes")
    record = {"pid": os.getpid(), "remote_dir": simulator._remote_dir, "nodes": nodes}
    existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    if not isinstance(existing, list):
        raise ValueError("invalid PD resource record")
    existing.append(record)
    temporary = path.with_name(path.name + ".tmp")
    if temporary.is_symlink():
        raise ValueError("PD resource temporary file cannot be a symbolic link")
    temporary.write_text(json.dumps(existing, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def _alive(pid):
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        raise ValueError("missing PD controller process identity")
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError as exc:
        raise ValueError(f"cannot determine PD process state: {pid}") from exc
    return True


def validate_resources(root, marker, records):
    """Rebind recorded targets to the original brief and resource grant."""
    from domain_agents.optix.pd_baseline import load_pd_baseline
    from domain_agents.optix.pd_resources import pd_nodes_from_plan, port_allowed

    brief = json.loads((root / "handoff_brief.json").read_text(encoding="utf-8"))
    deployment = load_pd_baseline(brief)
    grant = brief["resource_grant"]
    binding = json.loads(marker.with_name("tuner-resource-grant.json").read_text(encoding="utf-8"))
    if binding != {"grant": grant, "deployment": deployment}:
        raise ValueError("PD resource grant differs from the original brief")
    authorized = pd_nodes_from_plan(deployment, grant)
    for record in records:
        for node in record.get("nodes", []):
            config = node["config"]
            matches = [item for item in authorized if item["host"] == config.get("ssh_ip")
                       and (item.get("container") or {}).get("id") == config.get("docker_container_id")
                       and item["ssh_port"] == config.get("ssh_port")
                       and item["ssh_user"] == config.get("ssh_user")]
            allowed_devices = {device for item in matches for device in item["runtime_device_ids"]}
            if (not matches or not set(config.get("gpu_ids") or []).issubset(allowed_devices)
                    or any(not port_allowed(grant, config["ssh_ip"], port) for port in node["ports"])):
                raise ValueError("recorded PD resources exceed the Tuner grant")


def cleanup(workspace, marker, executor_factory=None):
    """Stop the recorded placement and require the plugin's clean check to pass."""
    marker = Path(marker)
    root = Path(workspace).resolve()
    if marker.is_symlink() or not marker.resolve().is_relative_to(root):
        raise ValueError("PD marker escapes workspace")
    spawn = root / "spawn.json"
    if spawn.is_symlink() or not spawn.is_file():
        raise ValueError("OptiX invocation record is unavailable")
    invocation = json.loads(spawn.read_text(encoding="utf-8"))
    metadata = json.loads(marker.read_text(encoding="utf-8"))
    path = marker.with_name("tuner-pd-resources.json")
    if path.is_symlink() or not path.is_file():
        raise ValueError("PD resource record is unavailable")
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError("PD resource record is empty")
    if (_alive(invocation.get("pid")) or _alive(metadata.get("controller_pid"))
            or any(_alive(item.get("pid")) for item in records)):
        raise ValueError("PD controller is still running")
    validate_resources(root, marker, records)
    if executor_factory is None:
        from vllm_pd_simulator.tools.ssh_remote_tools import SshRemote

        def executor_factory(config):
            return SshRemote(host=config["ssh_ip"], ssh_port=config["ssh_port"], ssh_user=config["ssh_user"],
                             docker_container_id=config.get("docker_container_id"),
                             docker_use_sudo=config.get("docker_use_sudo", False))

    for record in records:
        directory = record.get("remote_dir")
        if not isinstance(directory, str) or not directory.startswith("/") or not record.get("nodes"):
            raise ValueError("invalid PD recorded placement")
        for node in record["nodes"]:
            config = node["config"]
            devices = config.get("gpu_ids") or []
            ports = node["ports"]
            if any(type(x) is not int or x < 0 for x in devices) or any(
                type(x) is not int or not 1 <= x <= 65535 for x in ports
            ):
                raise ValueError("invalid PD recorded resources")
            args = ""
            if devices:
                args += " --gpus " + shlex.quote(",".join(map(str, devices)))
            if ports:
                args += " --port " + shlex.quote(",".join(map(str, ports)))
            if not args:
                raise ValueError("PD cleanup has no recorded devices or ports")
            executor = executor_factory(config)
            try:
                prerequisites = "command -v netstat >/dev/null"
                if devices:
                    prerequisites += " && command -v npu-smi >/dev/null && npu-smi info >/dev/null"
                ready = executor.run(prerequisites, hide=True, warn=True, timeout=30)
                if not ready.ok:
                    raise ValueError("PD cleanup probes are unavailable")
                prefix = "REMOTE_DIR=" + shlex.quote(directory) + " bash "
                stop = executor.run(prefix + shlex.quote(directory + "/stop_pd_process.sh") + args,
                                    hide=True, warn=True, timeout=90)
                if not stop.ok:
                    raise ValueError("PD stop failed")
                check = executor.run(prefix + shlex.quote(directory + "/check_pd_process.sh") + args,
                                     hide=True, warn=True, timeout=30)
                if not check.ok or check.stdout.strip() or "[WARN]" in check.stderr:
                    raise ValueError("PD cleanup remains unconfirmed")
            finally:
                executor.close()
    from optix.optimizer.agentic.pd_state import finish_interrupted_attempt, read_attempts
    from optix.optimizer.pd_adapter import verify_saved_shutdown

    for attempt in read_attempts(marker.parent):
        if not attempt.get("cleanup_confirmed"):
            verify_saved_shutdown(attempt)
        finish_interrupted_attempt(attempt)
        archive = Path(attempt.pop("archive")) / "deployment.json"
        archive.write_text(json.dumps(attempt, indent=2), encoding="utf-8")
    path.unlink()
    marker.unlink()


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: python -m domain_agents.optix.pd_recovery WORKSPACE MARKER")
    cleanup(sys.argv[1], sys.argv[2])


if __name__ == "__main__":
    main()
