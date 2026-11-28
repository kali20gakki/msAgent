"""域集成测试使用的服务管理器替身。"""

from __future__ import annotations

import json
import os
from pathlib import Path

from tuner.resources.service import ServiceHandle


class FakeService:
    """记录服务启停，并维护与实际服务相同的 PID 和租约文件。"""

    def __init__(self, *, healthy: bool = True, run_dir: Path | None = None) -> None:
        self.healthy = healthy
        self.running = False
        self.start_count = 0
        self.stop_count = 0
        self.run_dir = run_dir

    def is_running(self) -> bool:
        return self.running

    def read_pid(self) -> int | None:
        return os.getpid() if self.running else None

    def _write_artifacts(self, port: int) -> None:
        if self.run_dir is None:
            return
        baseline = self.run_dir / "baseline"
        baseline.mkdir(parents=True, exist_ok=True)
        (baseline / "serve.pid").write_text(str(os.getpid()), encoding="utf-8")
        (baseline / "service_lease.json").write_text(
            json.dumps(
                {
                    "pid": os.getpid(),
                    "pgid": os.getpid(),
                    "port": port,
                    "pid_namespace": {"hostname": "test", "in_container": False},
                    "stop_command": "kill -- -1234",
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    def _clear_artifacts(self) -> None:
        if self.run_dir is None:
            return
        for name in ("serve.pid", "service_lease.json"):
            (self.run_dir / "baseline" / name).unlink(missing_ok=True)

    def start(self, command, *, port, env=None, cwd=None) -> ServiceHandle:
        self.start_count += 1
        self.running = True
        self._write_artifacts(port)
        return ServiceHandle(
            pid=1234,
            pgid=1234,
            port=port,
            command=list(command),
            log_path=Path("serve.log"),
            pid_path=Path("serve.pid"),
        )

    def start_resolved(self, resolved, *, reuse_running=True, health_timeout_sec=900, cwd=None):
        if self.running and reuse_running:
            return {"pid": self.read_pid(), "port": resolved["port"], "reused": True}
        if self.running:
            self.stop()
        handle = self.start(resolved["serve_command"], port=resolved["port"],
                            env=resolved.get("env"), cwd=cwd)
        if not self.wait_healthy(resolved["port"], timeout_sec=health_timeout_sec):
            raise ValueError("service readiness timed out")
        return {"pid": handle.pid, "pgid": handle.pgid, "port": resolved["port"], "reused": False}

    def wait_healthy(self, port, *, timeout_sec=0.0) -> bool:
        if not self.healthy:
            self.running = False
            self._clear_artifacts()
        return self.healthy

    def stop(self, *, timeout_sec=0.0) -> bool:
        self.stop_count += 1
        self.running = False
        self._clear_artifacts()
        return True
