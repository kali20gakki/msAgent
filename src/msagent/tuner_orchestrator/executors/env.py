"""环境解析与预检的执行器（PREFLIGHT 阶段）。

两个动作：

- ``env.resolve`` 调用 ``resolve_e2e_config.py``，把 ``e2e_config.yaml`` 解析为
  启动命令、基准参数与采集参数，结果落至 ``baseline/resolved.json``。后续所有阶段
  以该文件为唯一配置来源，不再各自读取原始 YAML。
- ``env.check_aisbench`` 调用 ``check_aisbench_env.py`` 核对 AISBench 运行环境。
  该检查不通过时整轮度量无从谈起，故归入预检而非留到执行基准时才发现。

两者均不产生副作用，可安全重试。
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from msagent.tuner_orchestrator.executors.base import (
    ERROR_CONTRACT,
    ERROR_ENVIRONMENT,
    ExecutorDeps,
    aisbench_candidates,
    aisbench_env,
    artifact,
    failed,
    probe_aisbench,
    probe_torch_npu,
    succeeded,
    torch_npu_candidates,
)
from msagent.tuner_orchestrator.state import envsnap, health
from msagent.tuner_orchestrator.tasks.model import RunnerContext, TaskResult

__all__ = [
    "check_aisbench",
    "preflight_check",
    "profiler_enabled",
    "register",
    "resolve",
]

E2E_SKILL = "vllm-operator-e2e-test"
RESOLVED_REL_PATH = "baseline/resolved.json"
PREFLIGHT_REPORT_REL_PATH = "baseline/preflight_report.json"
PREFLIGHT_LOG_REL_PATH = "state/preflight.log"
# 服务启动参数中启用采集能力的开关。采集窗口的起止请求依赖它，而它只能在启动时
# 指定——基线与采集复用同一服务实例，启动后无法补加。
PROFILER_FLAG = "--profiler-config"
# 预检必须可用的命令行工具
REQUIRED_TOOLS = ("vllm", "npu-smi")


def profiler_enabled(resolved: dict[str, Any]) -> bool:
    """入：``resolved`` 已解析配置。出：服务启动命令是否带采集配置。

    该开关在配置中默认关闭，因此并非所有 run 都会启用；是否构成问题取决于本次
    run 会不会执行采集阶段，由 PREFLIGHT 门禁判断。
    """
    command = resolved.get("serve_command")
    if not isinstance(command, list):
        return False
    return any(str(item) == PROFILER_FLAG for item in command)


def resolve(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """解析 e2e 配置。

    入：``context.task.params`` 支持 ``config``（配置文件路径）、``npu_devices``
    （覆盖可见卡号）、``port``（覆盖端口）。
    出：成功时产物为 ``baseline/resolved.json``，指标含端口、卡号与服务启动命令长度；
    解析失败或产物缺少关键字段时判失败。
    """
    params: dict[str, Any] = context.task.params
    output_path = deps.run_dir / RESOLVED_REL_PATH

    args = [
        "--config",
        str(params.get("config", "e2e_config.yaml")),
        "--output",
        str(output_path),
    ]
    if params.get("npu_devices"):
        args += ["--npu-devices", str(params["npu_devices"])]
    if params.get("port"):
        args += ["--port", str(params["port"])]

    result = deps.scripts.run(
        E2E_SKILL,
        "resolve_e2e_config.py",
        args,
        output_path=output_path,
        cwd=params.get("cwd"),
        timeout_sec=params.get("timeout_sec"),
        log_path=deps.run_dir / PREFLIGHT_LOG_REL_PATH,
    )
    if not result.ok:
        return failed(f"解析 e2e 配置失败：{result.error_summary()}", ERROR_ENVIRONMENT)

    resolved = result.output
    if not isinstance(resolved, dict):
        return failed(
            f"{RESOLVED_REL_PATH} 未生成或内容非 JSON 对象"
            "——先核对 e2e 配置输入与解析脚本的日志输出，再重跑本任务",
            ERROR_CONTRACT,
        )
    missing = [
        key for key in ("serve_command", "aisbench_args", "port") if key not in resolved
    ]
    if missing:
        return failed(
            f"{RESOLVED_REL_PATH} 缺少必需字段：{'、'.join(missing)}"
            "——在 e2e 配置里补上对应项后重跑",
            ERROR_CONTRACT,
        )

    return succeeded(
        artifacts=[artifact(RESOLVED_REL_PATH, "resolved_config")],
        metrics={
            "port": resolved.get("port"),
            "npu_devices": resolved.get("npu_devices"),
            "model_path": resolved.get("model_path"),
            "served_model_name": resolved.get("served_model_name"),
            # 服务是否带采集配置。不在此判断缺失与否——该配置只有将执行采集的 run
            # 才需要（PF-6 门禁按意图模式与旁路情况判断），执行器只记事实。
            "profiler_enabled": profiler_enabled(resolved),
        },
        evidence=[
            {"path": RESOLVED_REL_PATH, "fields": ["serve_command", "aisbench_args"]}
        ],
    )


def preflight_check(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """核对环境事实并落盘预检报告。

    入：``context.task.params`` 支持 ``resolved``（已解析配置，缺省时从
    ``baseline/resolved.json`` 读取）、``tools``（需核对的命令行工具，默认 vllm 与
    npu-smi）。
    出：产物为 ``baseline/preflight_report.json``，含模型路径是否存在、工具是否齐备、
    端口是否可用三项事实；任一项不成立**仍按成功落盘**——该报告是 PF-2/PF-3/PF-5
    门禁的输入，判断归谓词，此处只负责把事实查清。

    任务失败仅指检查本身没做成（如配置不可读）。
    """
    params: dict[str, Any] = context.task.params
    resolved = params.get("resolved") or _load_resolved(deps)
    if not isinstance(resolved, dict):
        return failed("缺少已解析配置，无法核对环境", ERROR_CONTRACT)

    model_path = str(resolved.get("model_path") or "")
    # 显式传入的空列表表示"不核对工具"，不得被默认值取代，故按"是否为 None"判断缺省
    raw_tools = params.get("tools")
    tools = tuple(REQUIRED_TOOLS if raw_tools is None else raw_tools)
    port = int(resolved.get("port") or 0)

    missing_tools = [name for name in tools if shutil.which(name) is None]
    dataset = params.get("dataset")

    # 探测带 torch_npu 的解释器：控制面装在隔离工具环境里，而 torch_npu 装在系统
    # Python，离线解析 profiler 数据必须用后者。在此探明并落盘，PROFILE 阶段直接
    # 取用——否则要等采集跑完数分钟才在解析那一步失败（PF-9 门禁据此放行）。
    npu_python: str | None = None
    npu_probed: list[str] = []
    if params.get("probe_torch_npu", True):
        for candidate in torch_npu_candidates(resolved, params.get("torch_npu_python")):
            npu_probed.append(candidate)
            if probe_torch_npu(deps, candidate):
                npu_python = candidate
                break
    report = {
        "dataset": dataset,
        "dataset_present": bool(dataset) and Path(str(dataset)).is_file(),
        "model_path": model_path,
        "model_path_exists": bool(model_path) and Path(model_path).exists(),
        "tools_checked": list(tools),
        "tools_missing": missing_tools,
        "tools_available": not missing_tools,
        "port": port,
        "port_available": _port_available(port),
        "npu_devices": resolved.get("npu_devices"),
        "profiler_enabled": profiler_enabled(resolved),
        "torch_npu_python": npu_python,
        "torch_npu_available": npu_python is not None,
        "torch_npu_probed": npu_probed,
    }

    output_path = deps.run_dir / PREFLIGHT_REPORT_REL_PATH
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return succeeded(
        artifacts=[artifact(PREFLIGHT_REPORT_REL_PATH, "preflight_report")],
        metrics=report,
        evidence=[
            {
                "path": PREFLIGHT_REPORT_REL_PATH,
                "fields": ["model_path_exists", "tools_available", "port_available"],
            }
        ],
    )


def _load_resolved(deps: ExecutorDeps) -> dict[str, Any] | None:
    """入：``deps`` 共用依赖。出：``baseline/resolved.json`` 的内容；不可读时为 None。"""
    path = deps.run_dir / RESOLVED_REL_PATH
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _port_available(port: int) -> bool:
    """入：``port`` 端口号。出：该端口当前是否可绑定。

    以实际绑定判断而非查进程表：端口可能被本机其他用户的进程占用，进程表不一定
    可见，而绑定失败是确定的。
    """
    if port <= 0:
        return False
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def check_aisbench(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """核对 AISBench 运行环境。

    入：``context.task.params`` 支持 ``resolved``（已解析配置，缺省时从
    ``baseline/resolved.json`` 读取）、``env_cmd``（环境激活命令）与 ``python``
    （AISBench 使用的解释器）；后两者显式给出时优先，否则取自配置的 ``aisbench`` 段。
    出：成功时指标记录检查通过与实际使用的解释器；不通过时仍按成功落盘（结论并入
    预检报告，由 PF-7 决定是否放行）。

    **解释器显式探测，不交给 PATH。** 检查脚本原先把 ``--python`` 默认成裸
    ``"python"``，于是"AISBench 装没装"取决于调用方的 PATH 顺序：真机上曾因给 PATH
    前置了另一个虚拟环境的 bin 目录，同一份环境、同一份代码，PF-7 从通过翻成不通过，
    而排查方向完全指向别处。此处先逐个候选探测 ``import ais_bench``，把**探到的绝对
    路径**传给检查脚本，并随报告落盘——与 PF-9 对 torch_npu 的处置同一手法。
    """
    params: dict[str, Any] = context.task.params
    resolved = params.get("resolved") or _load_resolved(deps) or {}
    if not isinstance(resolved, dict):
        resolved = {}
    env_cmd, configured = aisbench_env(resolved, params)

    probed: list[str] = []
    interpreter: str | None = None
    for candidate in aisbench_candidates(resolved, configured):
        probed.append(candidate)
        if probe_aisbench(deps, candidate):
            interpreter = candidate
            break

    args: list[str] = []
    if env_cmd:
        args += ["--env-cmd", env_cmd]
    # 探到的优先；一个都没探到时退回配置值（可能需要 env_cmd 激活后才可见），
    # 仍为空则不传，由检查脚本自行处置并在报告里说明
    chosen = interpreter or configured
    if chosen:
        args += ["--python", chosen]

    result = deps.scripts.run(
        E2E_SKILL,
        "check_aisbench_env.py",
        args,
        timeout_sec=params.get("timeout_sec", 300),
        log_path=deps.run_dir / PREFLIGHT_LOG_REL_PATH,
    )
    ok = result.ok
    # 结果并入预检报告，使 PF-7 门禁可以消费它——只记事实不作判断，与本模块其余
    # 检查一致。解释器与候选一并落盘：PF-7 不通过时，第一个要问的就是"查的是哪个
    # python"，而这个事实事后无法复原。
    _merge_preflight_report(
        deps,
        {
            "aisbench_env_ok": ok,
            "aisbench_python": chosen,
            "aisbench_probed": probed,
            "aisbench_env_cmd": env_cmd,
        },
    )
    if not ok:
        return succeeded(
            # 报告被就地更新了，故必须重新声明——产物声明同时也是"当前内容"的登记，
            # 改了不声明会让登记的摘要停留在上一次，而派发前与阶段出口的 hash 校验
            # 会把这种陈旧登记报成"产物被改动"（真机之前没有校验，故一直无人察觉）
            artifacts=[artifact(PREFLIGHT_REPORT_REL_PATH, "preflight_report")],
            metrics={
                "aisbench_env_ok": False,
                "aisbench_python": chosen,
                "detail": result.error_summary(),
            },
        )
    return succeeded(
        artifacts=[artifact(PREFLIGHT_REPORT_REL_PATH, "preflight_report")],
        metrics={"aisbench_env_ok": True, "aisbench_python": chosen},
    )


def _merge_preflight_report(deps: ExecutorDeps, updates: dict[str, Any]) -> None:
    """入：``deps`` 共用依赖、``updates`` 要并入的字段。
    出：无（就地更新 ``baseline/preflight_report.json``）。

    多个检查动作共享同一份报告，因为门禁从产物读取事实，而一个阶段一份报告比
    每个检查各写一个文件更便于排查。
    """
    path = deps.run_dir / PREFLIGHT_REPORT_REL_PATH
    report: dict[str, Any] = {}
    try:
        existing = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(existing, dict):
            report = existing
    except (OSError, json.JSONDecodeError):
        report = {}
    report.update(updates)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    except OSError:
        pass


def env_snapshot(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """落一份复测前的环境快照。

    入：``context.task.params`` 需含 ``scope``（``baseline`` 或 ``round-N``）；
    支持 ``phase``（``before`` / ``after``，仅作标注）。
    出：成功时产物为 ``<scope>/env_snapshot.json``。

    **复用健康采样的读数，不另起一次 npu-smi。** 健康采样每 tick 已采过并落盘，
    复用它既省一次子进程，也保证"判可比性用的读数"与"判硬阻塞用的读数"同源——
    两份独立采样会在边界上给出互相矛盾的结论。

    **采不到也落盘，不判失败。** 快照的用途是比对，而"这次没采到"本身就是比对要知道
    的事实（见 ``envsnap.compare`` 对 unknown 的处理）。判失败会让一次采样失败升级成
    阶段卡住，而它本该只是"这轮可比性无从校验"。
    """
    params: dict[str, Any] = context.task.params
    scope = str(params.get("scope") or "")
    if not scope:
        return failed(
            "缺少 scope，无法确定快照落点"
            "——派发参数里带上 scope（before / after）后重提",
            ERROR_CONTRACT,
        )

    health_latest = None
    data = _read_json(deps.run_dir / health.HEALTH_REL_PATH)
    if isinstance(data, dict) and isinstance(data.get("latest"), dict):
        health_latest = data["latest"]

    payload = envsnap.capture(
        health_latest=health_latest, phase=str(params.get("phase") or "")
    )
    output = envsnap.snapshot_path(deps.run_dir, scope)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    rel = output.relative_to(deps.run_dir).as_posix()
    return succeeded(
        artifacts=[artifact(rel, "env_snapshot")],
        metrics={
            "scope": scope,
            "sampled": len(payload["values"]),
            "unknown": len(payload["unknown"]),
        },
        evidence=[{"path": rel, "fields": ["values"]}],
    )


def _read_json(path: Path) -> Any | None:
    """入：``path`` 文件路径。出：解析后的对象；不可读时为 None。"""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def register(registry: Any, deps: ExecutorDeps) -> None:
    """入：``registry`` 执行器注册表、``deps`` 共用依赖。出：无（登记本模块的动作）。"""
    registry.register("env.resolve", lambda ctx: resolve(ctx, deps))
    registry.register("env.preflight_check", lambda ctx: preflight_check(ctx, deps))
    registry.register("env.check_aisbench", lambda ctx: check_aisbench(ctx, deps))
    registry.register("env.snapshot", lambda ctx: env_snapshot(ctx, deps))
