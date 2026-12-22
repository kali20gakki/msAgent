"""推理服务的启动与停止。

**启动**：以独立进程组方式后台启动，PID 写入 ``baseline/serve.pid``，启动命令与
配置快照写入 ``baseline/serve.log``。随后轮询 ``/v1/models`` 直到返回 200 或超时。

**停止**：读取 PID 文件，按**进程组**终止（Linux 下 ``killpg``）。服务会派生多个
子进程（worker、tokenizer 等），只杀主进程会留下孤儿继续占用显存与端口。

**禁止按命令行模式匹配查找进程**（如 ``pkill -f vllm``）：Tuner 自身的命令行参数
中也包含 "vllm" 字样，模式匹配会杀死 Tuner 进程本身。本模块只操作自己 PID 文件
记录的进程组，不扫描进程表。

Linux 为目标平台，使用进程组信号；Windows 下退化为终止进程树（开发期兼容）。
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

__all__ = ["ServiceHandle", "ServiceManager"]

# AISBench「起服 + 性能基线」的派单身份；服务登记在 <run_dir>/a/<此值>/service.json。
AISBENCH_DEPLOY_TASK = "bd"


def baseline_task_id(run_dir: Path, *, scope: str = "baseline") -> str:
    # AISBench kills by task marker inside the borrowed container. Distinguish runs and scopes.
    prefix = "fb-" if scope == "final_bench" else "bd-"
    return prefix + sha256(str(run_dir.resolve()).encode()).hexdigest()[:12]


def pd_task_id(run_dir: Path, *, scope: str = "baseline") -> str:
    # AISBench borrowed containers release by task marker. A fixed ID risks
    # stopping another Tuner run on a shared PD node.
    prefix = "fpd-" if scope == "final_bench" else "pd-"
    return prefix + sha256(str(run_dir.resolve()).encode()).hexdigest()[:12]


# 评测轮任务号前缀：范围 × 模式。与部署轮号（bd-/fb-/pd-/fpd-）区分开，
# 每轮再加轮号后缀，保证同一 run 的多轮、跨 run 的同号轮互不撞 marker。
_EVAL_TASK_PREFIX = {
    ("baseline", "perf"): "bp",
    ("baseline", "acc"): "ba",
    ("final_bench", "perf"): "fbp",
    ("final_bench", "acc"): "fba",
}


def eval_task_id(run_dir: Path, *, scope: str = "baseline", mode: str = "perf",
                 round_no: int = 1) -> str:
    """出：某一轮评测的 AISBench 任务号（``bp|ba|fbp|fba-<runhash>-<k>``）。

    轮号后缀让同一 mode 的多轮各有独立工作目录与任务标识：不然第二轮会读到
    第一轮冻结单，误报「口径不一致」。
    """
    try:
        prefix = _EVAL_TASK_PREFIX[(scope, mode)]
    except KeyError:
        raise ValueError(f"未知的评测任务范围/模式：{scope}/{mode}") from None
    return f"{prefix}-{sha256(str(run_dir.resolve()).encode()).hexdigest()[:12]}-{int(round_no)}"


def owned_aisbench_service(runtime: Path) -> dict[str, Any] | None:
    try:
        data = json.loads((runtime / "service.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or data.get("ownership") != "owned":
        return None
    try:
        released = json.loads((runtime / "tuner-release-confirmed.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        released = {}
    if (isinstance(released, dict) and released.get("service_id") == data.get("service_id")
            and released.get("task_state") == "RELEASED"):
        return None
    return data


def aisbench_service_record(run_dir: Path) -> tuple[Path, dict[str, Any]] | None:
    candidates = (
        pd_task_id(run_dir, scope="final_bench"),
        baseline_task_id(run_dir, scope="final_bench"),
        pd_task_id(run_dir),
        baseline_task_id(run_dir),
        AISBENCH_DEPLOY_TASK,
    )
    for task in candidates:
        runtime = run_dir / "a" / task
        if (service := owned_aisbench_service(runtime)) is not None:
            return runtime, service
    return None

# 停止服务时等待优雅退出的时长，超时后强制终止
GRACEFUL_STOP_TIMEOUT_SEC = 30.0
# 健康检查的轮询间隔
HEALTH_POLL_INTERVAL_SEC = 5.0
# 强制终止用的信号。Windows 无 SIGKILL，该平台下 _signal_group 改用 taskkill /F，
# 信号值不参与实际发送，此处仅作占位。
if sys.platform == "win32":
    FORCE_KILL_SIGNAL = signal.SIGTERM
else:
    FORCE_KILL_SIGNAL = signal.SIGKILL


@dataclass
class ServiceHandle:
    """一次服务启动的句柄。

    ``pgid`` 为进程组 ID（Linux），停止时按它终止整组；Windows 下与 ``pid`` 相同。
    """

    pid: int
    pgid: int
    port: int
    command: list[str]
    log_path: Path
    pid_path: Path

    def as_dict(self) -> dict[str, Any]:
        """出：可序列化字典（供生效态记录与事件）。"""
        return {
            "pid": self.pid,
            "pgid": self.pgid,
            "port": self.port,
            "command": self.command,
            "log_path": str(self.log_path),
        }


class ServiceManager:
    """服务进程的生命周期管理。

    入参 ``run_dir`` 决定 PID 文件与日志的位置（``baseline/serve.pid`` 与
    ``baseline/serve.log``）；``health_check`` 为可替换的健康检查函数，便于测试。
    """

    def __init__(
        self,
        run_dir: Path,
        *,
        health_check: Any | None = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.pid_path = self.run_dir / "baseline" / "serve.pid"
        self.log_path = self.run_dir / "baseline" / "serve.log"
        self.lease_path = self.run_dir / "baseline" / "service_lease.json"
        self._health_check = health_check

    @property
    def deployment_manager(self):
        from domain_agents.common.model_service import DeploymentManager
        return DeploymentManager(self.run_dir / "baseline" / "deployment")

    def start_deployment(self, plan, *, timeout_sec=None):
        from tuner.state.reconcile import _pid_alive
        from domain_agents.common.model_service import PlanError
        pid = self.read_pid()
        if pid is not None and _pid_alive(pid):
            raise PlanError("legacy local service is still registered; stop it before multi-target deployment")
        if timeout_sec is not None:
            plan = {**plan, "health_timeout_seconds": timeout_sec}
        result = self.deployment_manager.start(plan)
        # Preserve BL-5's existing registration view; never place a remote PID
        # in serve.pid (local cleanup could signal an unrelated host process).
        self.lease_path.parent.mkdir(parents=True, exist_ok=True)
        self.lease_path.write_text(json.dumps({"deployment": True, "session_id": result["session_id"],
            "endpoint": plan["endpoint"], "port": plan["endpoint"]["port"],
            "nodes": plan["nodes"], "receipts": result["receipts"]}), encoding="utf-8")
        return result

    def start_resolved(self, resolved, *, reuse_running=True, health_timeout_sec="recipe", cwd=None):
        """Shared lifecycle for both local and multi-target execution inputs.

        Old PID-backed sessions are stopped before migration. DeploymentManager
        only reuses a matching plan and confirms health of every service.
        ``health_timeout_sec``: seconds to wait for health, ``None`` to leave the
        plan's own frozen ``health_timeout_seconds`` untouched, or ``"recipe"``
        (default) for the same thing.
        """
        from domain_agents.common.model_service.plan import from_resolved, fingerprint
        plan = from_resolved(resolved)
        if cwd is not None and resolved.get("deployment") is None:
            plan["services"][0]["cwd"] = str(cwd)
        if health_timeout_sec not in ("recipe", None):
            plan["health_timeout_seconds"] = health_timeout_sec
        old = self.deployment_manager.read()
        same = bool(old and old["state"] != "stopped" and old["plan_sha256"] == fingerprint(plan))
        if old and old["state"] != "stopped" and (not reuse_running or not same):
            self.stop()
        elif self.read_pid() is not None:
            self.stop()
        state = self.start_deployment(plan)
        receipt = next(iter(state.get("receipts", {}).values()), {})
        return {"deployment": True, "session_id": state["session_id"],
                "port": plan["endpoint"]["port"], "state": state["state"],
                "pid": receipt.get("pid"), "pgid": receipt.get("pgid"),
                "reused": bool(reuse_running and same)}

    # ------------------------------------------------------------ 启动

    def start(
        self,
        command: list[str],
        *,
        port: int,
        env: dict[str, str] | None = None,
        cwd: Path | None = None,
    ) -> ServiceHandle:
        """后台启动服务并记录 PID。

        入：``command`` 启动命令（已解析为参数列表）、``port`` 服务端口、
        ``env`` 额外环境变量（与当前环境合并，典型为 ``ASCEND_RT_VISIBLE_DEVICES``）、
        ``cwd`` 工作目录。
        出：:class:`ServiceHandle`。进程以独立进程组启动，便于整组终止。

        注意本方法不等待服务就绪，需随后调用 :meth:`wait_healthy`。
        """
        self.pid_path.parent.mkdir(parents=True, exist_ok=True)
        merged_env = {**os.environ, **(env or {})}

        with self.log_path.open("a", encoding="utf-8") as log:
            log.write(f"\n=== start {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
            log.write(f"command: {' '.join(command)}\n")
            if env:
                log.write(f"env: {env}\n")
            log.flush()

            popen_kwargs: dict[str, Any] = {
                "stdout": log,
                "stderr": subprocess.STDOUT,
                "cwd": str(cwd) if cwd else None,
                "env": merged_env,
            }
            if sys.platform == "win32":
                # Windows：新建进程组，便于后续整组终止
                popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            else:
                # Linux：setsid 使服务脱离当前会话，成为新进程组的组长。
                # 这样终止时可按组杀，不会漏掉服务派生的 worker 子进程。
                popen_kwargs["start_new_session"] = True

            process = subprocess.Popen(command, **popen_kwargs)

        if sys.platform == "win32":
            pgid = process.pid
        else:
            pgid = os.getpgid(process.pid)
        self.pid_path.write_text(str(process.pid), encoding="utf-8")
        self._write_lease(process.pid, pgid, port, env)

        return ServiceHandle(
            pid=process.pid,
            pgid=pgid,
            port=port,
            command=command,
            log_path=self.log_path,
            pid_path=self.pid_path,
        )

    def _write_lease(
        self, pid: int, pgid: int, port: int, env: dict[str, str] | None
    ) -> None:
        """登记服务占用的进程、端口与计算卡。

        入：``pid`` 进程号、``pgid`` 进程组号、``port`` 端口、``env`` 启动时追加的
        环境变量（卡号从中取）。出：无（写 ``baseline/service_lease.json``）。

        同时记录该进程号所属的 PID 命名空间身份。控制面在容器内运行时，PID 文件里
        的进程号在宿主机上指向另一个进程甚至不存在——按它在宿主机执行终止会打错
        目标，而显存与端口不会释放。故一并给出在当前部署下可直接使用的终止命令。
        """
        namespace = _pid_namespace()
        stop_command = f"kill -- -{pgid}"
        if namespace.get("in_container"):
            stop_command = (
                f"docker exec <容器名> kill -- -{pgid}"
                "  # 进程号属容器命名空间，须在容器内终止"
            )
        payload = {
            "pid": pid,
            "pgid": pgid,
            "port": port,
            "npu_devices": (env or {}).get("ASCEND_RT_VISIBLE_DEVICES"),
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "pid_namespace": namespace,
            "stop_command": stop_command,
        }
        try:
            self.lease_path.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        except OSError:
            pass  # 登记失败不应阻止服务启动，缺登记由 BL-5 门禁反映

    def wait_healthy(self, port: int, *, timeout_sec: float = 600.0) -> bool:
        """轮询服务健康端点直到就绪。

        入：``port`` 服务端口、``timeout_sec`` 超时秒数（服务加载模型通常需要数分钟）。
        出：是否在超时前就绪。
        """
        check = self._health_check or _default_health_check
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            if check(port):
                return True
            time.sleep(HEALTH_POLL_INTERVAL_SEC)
        return False

    # ------------------------------------------------------------ 停止

    def stop(self, *, timeout_sec: float = GRACEFUL_STOP_TIMEOUT_SEC) -> bool:
        """终止本 run 登记的服务。

        入：``timeout_sec`` 等待优雅退出的时长，超时则强制终止。
        出：是否执行了终止操作（无登记或进程已退出时返回 False）。

        旧 deployment 走 registry.stop，AISBench PD 走原 runtime 的 release。
        AISBench 单机沿用本地任务进程标记，旧单机按 PID 文件 killpg。
        """
        registered = self.deployment_manager.read()
        if registered and registered["state"] != "stopped":
            self.deployment_manager.stop()
            self._clear_pid_file()
            return True
        record = aisbench_service_record(self.run_dir)
        if record is not None:
            runtime, deployed = record
            from tuner.resources.aisbench_release import stop

            scope_dir = "final_bench" if runtime.name.startswith(("fb-", "fpd-")) else "baseline"
            config = self.run_dir / scope_dir / "aisbench/delivery" / runtime.name / "control.json"
            try:
                return stop(runtime, deployed, max(timeout_sec, 180.0), config=config)
            except (KeyError, TypeError, ValueError, subprocess.SubprocessError) as exc:
                raise OSError(f"AISBench BASELINE 服务未确认释放：{exc}") from exc
        pid = self.read_pid()
        if pid is None:
            return False

        from tuner.state.reconcile import _pid_alive

        if not _pid_alive(pid):
            self._clear_pid_file()
            return False

        _signal_group(pid, signal.SIGTERM)
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            if not _pid_alive(pid):
                self._clear_pid_file()
                return True
            time.sleep(0.5)

        # 优雅退出超时：强制终止整组
        _signal_group(pid, FORCE_KILL_SIGNAL)
        time.sleep(1.0)
        self._clear_pid_file()
        return True

    def read_pid(self) -> int | None:
        """入：无。出：PID 文件中记录的进程号；文件不存在或内容非法时返回 None。"""
        try:
            return int(self.pid_path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            return None

    def is_running(self) -> bool:
        """入：无。出：本 run 登记的服务是否仍存活。

        三条读法按优先级：多目标 deployment 的 registry → AISBench 起的服
        （``<run_dir>/a/<task>/service.json`` 在场即视为已登记，健康由
        ``/v1/models`` 判）→ 旧单机 ``serve.pid`` 的进程活性。
        """
        registered = self.deployment_manager.read()
        if registered and registered["state"] != "stopped":
            return self.deployment_manager.status(health=True)["state"] == "ready"
        deployed = self.deployed_service()
        if deployed is not None:
            endpoint = str(deployed.get("endpoint") or "")
            return _endpoint_healthy(endpoint, str(deployed.get("health_path") or "/v1/models"))
        from tuner.state.reconcile import _pid_alive

        pid = self.read_pid()
        return pid is not None and _pid_alive(pid)

    def deployed_service(self) -> dict[str, Any] | None:
        """出：AISBench 起服的登记（``a/<task>/service.json``）；未部署时 None。

        只读登记文件，不探活——「登记在不在」与「服务活不活」是两个事实，
        调用方各取所需（BL-5 看前者、BL-1 看后者）。
        """
        record = aisbench_service_record(self.run_dir)
        return record[1] if record else None

    def _clear_pid_file(self) -> None:
        """出：无（删除 PID 文件与服务登记，避免后续误判服务仍在运行）。"""
        for path in (self.pid_path, self.lease_path):
            try:
                path.unlink()
            except OSError:
                pass


def _pid_namespace() -> dict[str, Any]:
    """出：当前进程所属 PID 命名空间的身份信息。

    含主机名、命名空间 inode 以及是否处于容器内。容器内外的进程号互不通用，记录
    这些信息才能判断 PID 文件里的号码在哪个视角下有效。
    """
    import socket

    info: dict[str, Any] = {"hostname": socket.gethostname(), "in_container": False}
    if sys.platform == "win32":
        return info
    try:
        info["ns_inode"] = os.readlink("/proc/self/ns/pid")
    except OSError:
        pass
    # 容器判别：cgroup 路径含 docker/containerd，或存在 /.dockerenv
    try:
        if Path("/.dockerenv").exists():
            info["in_container"] = True
        else:
            cgroup = Path("/proc/self/cgroup").read_text(encoding="utf-8")
            info["in_container"] = any(
                marker in cgroup for marker in ("docker", "containerd", "kubepods")
            )
    except OSError:
        pass
    return info


def _signal_group(pid: int, sig: int) -> None:
    """向进程所在的整个进程组发送信号。

    入：``pid`` 组长进程号、``sig`` 信号。出：无（进程已退出时静默忽略）。

    Linux 用 ``killpg``——服务派生的 worker 子进程同属一组，只杀主进程会留下孤儿
    继续占用显存与端口。Windows 无进程组信号，退化为 ``taskkill /T`` 终止进程树。
    """
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(pid)],
            check=False,
            capture_output=True,
        )
        return
    try:
        os.killpg(os.getpgid(pid), sig)
    except ProcessLookupError:
        pass  # 进程已退出
    except PermissionError:
        # 无权限终止（跨用户进程）：退化为只杀主进程
        try:
            os.kill(pid, sig)
        except OSError:
            pass
    except OSError:
        pass


def _default_health_check(port: int) -> bool:
    """默认健康检查：请求 ``/v1/models`` 并判断是否返回 200。

    入：``port`` 服务端口。出：服务是否就绪。
    """
    from tuner.resources.http import get_ok

    return get_ok(f"http://127.0.0.1:{port}/v1/models", timeout_sec=5.0)


def _endpoint_healthy(endpoint: str, health_path: str = "/v1/models") -> bool:
    """入：``service.json`` 里的 ``endpoint``（形如 ``http://<ip>:<port>``）。
    出：``<endpoint>/v1/models`` 是否返回 200。

    AISBench 起服绑的是容器 IP 而非 loopback，所以这里按登记的 endpoint 探，
    不能像单机路径那样写死 ``127.0.0.1``。
    """
    from tuner.resources.http import get_ok

    return bool(endpoint and health_path.startswith("/")) and get_ok(
        f"{endpoint.rstrip('/')}{health_path}", timeout_sec=5.0)
