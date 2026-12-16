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

import importlib.util
import json
import os
import shutil
import socket
import subprocess
import sys
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tuner.domains import bench_spec
from tuner.executors.base import (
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
from tuner.executors.probe import port_bind_available
from tuner.state import envsnap, health
from tuner.tasks.model import RunnerContext, TaskResult

__all__ = [
    "check_aisbench",
    "preflight_check",
    "profiler_enabled",
    "register",
    "resolve",
    "versions",
]

SERVICE_SKILL = "vllm-model-service"
BENCHMARK_SKILL = "aisbench-model-benchmark"
# resolve_cann_version.py 只读本机 CANN 安装信息（不带 --remote，不触发网络与远程
# 分支匹配——那部分是回灌流程专用，与"这个 run 跑在哪份 CANN 上"无关），复用它
# 而不重新派生探测逻辑：同一份判据分两处各自实现，迟早会漂移。
REBUILD_SKILL = "ascend-op-rebuild"
RESOLVE_CANN_SCRIPT = "resolve_cann_version.py"
RESOLVED_REL_PATH = "baseline/resolved.json"
PREFLIGHT_REPORT_REL_PATH = "baseline/preflight_report.json"
PREFLIGHT_LOG_REL_PATH = "state/preflight.log"
AISBENCH_ENV_REPORT_REL_PATH = "state/aisbench_env_report.json"
VERSIONS_REL_PATH = "baseline/env_versions.json"
# 仅记录用户起服配方是否启用画像，编排层不据此要求采集或解析。
PROFILER_FLAG = "--profiler-config"
# 预检必须可用的命令行工具
REQUIRED_TOOLS = ("vllm", "npu-smi")


def profiler_enabled(resolved: dict[str, Any]) -> bool:
    """入：``resolved`` 已解析配置。出：服务启动命令是否带采集配置。

    仅作配置事实记录，不参与编排预检门禁。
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
        "--orchestration-mode",
    ]
    if params.get("npu_devices"):
        args += ["--npu-devices", str(params["npu_devices"])]
    if params.get("port"):
        args += ["--port", str(params["port"])]
    if params.get("total_rounds") is not None:
        args += ["--total-rounds", str(params["total_rounds"])]
    if params.get("budget_minutes") is not None:
        args += ["--budget-minutes", str(params["budget_minutes"])]
    if params.get("token_budget") is not None:
        args += ["--token-budget", str(params["token_budget"])]
    if params.get("legacy_round_limits"):
        args += ["--legacy-round-limits"]

    result = deps.scripts.run(
        SERVICE_SKILL,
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
            # 用户服务配方的画像开关只记事实，不触发采集或门禁。
            "profiler_enabled": profiler_enabled(resolved),
        },
        evidence=[
            {"path": RESOLVED_REL_PATH, "fields": ["serve_command", "aisbench_args"]}
        ],
    )


def _probe_msprof_env() -> dict[str, Any]:
    """探测控制面上的 msprof-mcp 与 msprof-analyze 是否可用。"""
    mcp_path = shutil.which("msprof-mcp")
    analyze_available = (
        importlib.util.find_spec("msprof_analyze") is not None
        or shutil.which("msprof-analyze") is not None
    )
    return {
        "msprof_mcp_available": mcp_path is not None,
        "msprof_mcp_path": mcp_path,
        "msprof_analyze_available": analyze_available,
    }


def _probe_hyperparam_env() -> dict[str, Any]:
    """探测 hyperparam（OptiX）域运行所需的环境变量与 skill/解释器。"""
    missing: list[str] = []
    msmodeling_root = (os.environ.get("MSMODELING_ROOT") or "").strip()
    if not msmodeling_root or not Path(msmodeling_root).expanduser().is_dir():
        missing.append("MSMODELING_ROOT")
    else:
        skill_dir = Path(msmodeling_root).expanduser() / ".agents" / "skills" / "optix-assistant"
        if not skill_dir.is_dir():
            missing.append("MSMODELING_ROOT/.agents/skills/optix-assistant")

    optix_python = (os.environ.get("OPTIX_PYTHON") or "").strip()
    if not optix_python or (
        not Path(optix_python).expanduser().is_file() and shutil.which(optix_python) is None
    ):
        missing.append("OPTIX_PYTHON")

    return {
        "hyperparam_env_ok": not missing,
        "hyperparam_missing": missing,
    }


CANNBOT_REPO_URL = "https://gitcode.com/cann/cannbot-skills.git"
CANNBOT_CLONE_TIMEOUT_SEC = 600.0


def _probe_cannbot_env(context: RunnerContext) -> dict[str, Any]:
    """探测 kernel 域知识检索 MCP 的知识载荷（cannbot skills）是否就位。

    MCP 服务器进程（``python -m domain_agents.common.cannbot_mcp``）随控制面
    走，永远起得来——**缺的是知识载荷**：cannbot_mcp 按三级解析根目录
    （``CANNBOT_SKILLS_DIR`` 环境变量 > 包内 ``domain_agents/common/
    cannbot-skills/`` > 部署默认 ``/workspace/code/cannbot-skills``），源码
    树形态下包内载荷不存在、部署默认目录不保证有，载荷缺席时 MCP 连接照常
    成功而工具全部报「知识库缺失」——kernel agent 静默失去 CANN 知识检索
    （算子调优的参考库），run 走完但质量劣化，是软失败里最难发现的一种。

    判据与 cannbot_mcp._knowledge_error 同口径：根目录存在**且**至少含一个
    SKILL.md。解析级别落盘（env/bundled/default/none），自愈与人工处置都
    需要「现在指到哪」这个事实。

    **缺席即自愈**（make-operations-idempotent）：探不到时当场
    :func:`install_cannbot_skills` clone 到三级解析能吃到的位置，再按消费方
    同口径复验——自愈成功，报告落的就是真实就位（cannbot_skills_ok=True、
    cannbot_installed_this_run=True）；失败（无外网/超时/半 clone），报告保持缺失事实并附
    install_error，门（PF-17）据此拦——自愈失败不掩盖原事实。自愈只属于
    探针层（IO 归执行器），谓词保持纯判读（decide_next_phase 无 IO 契约）。
    """
    import domain_agents.common.cannbot_mcp as cannbot_mcp

    root = Path(cannbot_mcp.ROOT)
    has_payload = root.is_dir() and next(root.rglob("SKILL.md"), None) is not None
    install_error: str | None = None

    missing = not has_payload
    if missing:
        report = context.extra.get("step_progress")
        if report is not None:
            report(context.task.kind, "cannbot skills 缺失，正在下载…")
        installed = install_cannbot_skills()
        install_error = installed.get("error")
        # 复验按消费方同口径：装完重新解析（ROOT 是模块级常量，但三级解析
        # 的落点不变——clone 落在 DEFAULT_DIR 或 env 指向处，重新按判据查）
        root = Path(cannbot_mcp.ROOT)
        has_payload = root.is_dir() and next(root.rglob("SKILL.md"), None) is not None

    if os.environ.get("CANNBOT_SKILLS_DIR", "").strip():
        level = "env"
    elif (Path(cannbot_mcp.BUNDLED_DIR)).is_dir():
        level = "bundled"
    elif root == Path(cannbot_mcp.DEFAULT_DIR):
        level = "default" if has_payload else "none"
    else:
        level = "none"
    return {
        "cannbot_skills_ok": has_payload,
        "cannbot_installed_this_run": missing and has_payload and install_error is None,
        "cannbot_skills_root": str(root),
        "cannbot_resolve_level": level,
        "cannbot_skill_count": (len(list(root.rglob("SKILL.md"))) if has_payload else 0),
        "cannbot_install_error": install_error,
    }



def install_cannbot_skills(target_dir: str | None = None) -> dict[str, Any]:
    """预检自愈：cannbot 载荷缺失时从 gitcode 公有仓 clone 到位。出：结果面。

    目标目录优先 ``target_dir``，其次 ``CANNBOT_SKILLS_DIR`` 已配置的值，
    都没有才落部署默认 ``/workspace/code/cannbot-skills``——与 cannbot_mcp
    的三级解析序一致，装完无需改任何配置即被解析到。

    幂等（make-operations-idempotent）：目标已存在且非空目录时先 ``git pull``
    （--ff-only，本地不动不炸）， Fresh clone 才走 ``git clone``；网络失败/
    非零退出如实落 ``ok=False`` 与 stderr 尾部，调用方（preflight 门）据此
    决定拦或不拦——自愈失败不掩盖原缺失事实。
    """
    import domain_agents.common.cannbot_mcp as cannbot_mcp

    dest = Path(
        target_dir
        or os.environ.get("CANNBOT_SKILLS_DIR", "").strip()
        or cannbot_mcp.DEFAULT_DIR
    )
    action = "clone"
    # GIT_TERMINAL_PROMPT=0：凭据缺失时不弹交互（预检无人值守）；其余环境
    # 原样继承（PATH/代理/已有 helper 都保留）
    git_env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    try:
        if (dest / ".git").is_dir():
            result = subprocess.run(
                ["git", "-C", str(dest), "pull", "--ff-only"],
                capture_output=True, text=True,
                timeout=CANNBOT_CLONE_TIMEOUT_SEC, check=False,
                env=git_env,
            )
            action = "pull"
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            result = subprocess.run(
                ["git", "clone", CANNBOT_REPO_URL, str(dest)],
                capture_output=True, text=True,
                timeout=CANNBOT_CLONE_TIMEOUT_SEC, check=False,
                env=git_env,
            )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "action": action,
                "dest": str(dest), "error": f"{type(exc).__name__}: {exc}"}
    if result.returncode != 0:
        tail = (result.stderr or result.stdout or "").strip()[-400:]
        return {"ok": False, "action": action, "dest": str(dest),
                "error": f"exit={result.returncode}: {tail}"}
    # 装完按消费方同口径复验：有 SKILL.md 才算到位
    has_payload = dest.is_dir() and next(dest.rglob("SKILL.md"), None) is not None
    return {"ok": has_payload, "action": action, "dest": str(dest),
            "error": None if has_payload else "clone/pull 成功但目录无 SKILL.md"}



# agent 后端链预检必查的工具。逐项独立探测、缺失**全枚举**（PF-3 的
# missing_tools 同款），任何一项探不到都不提前返回——「修一个烧一轮 BASELINE
# 才撞下一个」的串行排雷形态就是提前返回养出来的。
AGENT_RUNTIME_TOOLS = ("claude", "node")
# 网关探活超时。真机（单核容器）TCP 连接毫秒级完成；连不通的环境 2s 足够
# 分清「拒绝/不可达」与「探活本身挂了」。
GATEWAY_PROBE_TIMEOUT_SEC = 2.0
# claude CLI 冒烟超时。CLI 自身冷启动在慢机（usercustomize 启动税同款环境）
# 可达数十秒，太短会把「慢」误判成「缺」；300s 与既有探针超时纪律一致。
CLAUDE_SMOKE_TIMEOUT_SEC = 300.0
# SDK 配置无 model 且环境无 CLAUDE_MODEL 时的静默回退值
# （agent_sdk.config.resolve_role 的 `or "sonnet"`）——回退发生在 agent
# 子进程内，预检只记录「会回退」这一事实，不拦车。
SONNET_FALLBACK_MODEL = "sonnet"


def agent_runtime_facts() -> dict[str, Any]:
    """探测 agent 后端链的事实：SDK 可 import、claude/node 可达、网关三键、连通。

    出：扁平事实字典，并入 ``baseline/preflight_report.json``——判断归谓词
    （PF-13/PF-14），此处只把事实查清。逐项**独立**探测：

    - ``agent_sdk_importable``：控制进程解释器能否 import claude_agent_sdk。
      裸 resume 丢 PYTHONPATH 时，父进程探不出＝子进程必然也 import 不了
      （spawn env 全量继承父进程环境）——fail-closed「usage unknown」在
      BASELINE 烧完之前就拦在 PREFLIGHT。
    - ``claude_cli_path``／``node_cli_path``：``shutil.which``，另记
      ``TUNER_CLAUDE_EXE`` 钉的路径（spawn_env_table 透传给 CC 运行时的发现面）。
    - ``claude_version``：``claude --version`` 冒烟（带超时）。装了但起不来
      （node 缺、包半装）在版本冒烟暴露，不在 KERNEL spawn 暴露。
    - ``anthropic_base_url``／``anthropic_key_set``／``anthropic_model``：三键
      在场性（**只记在没在，值不落盘**——URL 落盘无妨，key 落盘是泄密）。
    - ``gateway_reachable``：对 BASE_URL 的 TCP 探活。三键不在场时不探
      （探的地址没有意义），记 None；在场才探，False＝连不通。
    - ``model_defaulted_sonnet``：config 无 model 且 CLAUDE_MODEL 空＝agent
      会静默回退 ``sonnet``——只记事实加警告，不拦（部署形态不同）。
    - ``vllm_disable_usage_stats``：cpuinfo 雷的一行修是否已设（事实记录，
      不拦车——装机形态不同）。
    """
    missing: list[str] = []
    sdk_importable = importlib.util.find_spec("claude_agent_sdk") is not None
    if not sdk_importable:
        missing.append("claude_agent_sdk(PYTHONPATH)")

    claude_pinned = (os.environ.get("TUNER_CLAUDE_EXE") or "").strip()
    claude_path = shutil.which(claude_pinned) if claude_pinned else shutil.which("claude")
    if claude_pinned:
        # 钉值无效比「没钉」更糟：spawn 时 CC 运行时按钉值找，找不到即起不来
        if claude_path is None:
            missing.append("TUNER_CLAUDE_EXE")
    else:
        if shutil.which("claude") is None:
            missing.append("claude")
    claude_version = _claude_cli_version(claude_path)
    if claude_path is not None and claude_version is None:
        missing.append("claude(version)")

    node_path = shutil.which("node")
    if node_path is None:
        # node 只在 npm 装的 claude 下必需（py_shim 自包含拷贝自带 CLI）；
        # claude 探不到时 node 缺失大概率是连带，报 claude 就够——两行都报
        # 会把 py_shim 形态的机器误判成双缺
        if claude_path is not None:
            missing.append("node")

    base_url = (os.environ.get("ANTHROPIC_BASE_URL") or "").strip()
    key_set = bool(
        (os.environ.get("ANTHROPIC_API_KEY") or "").strip()
        or (os.environ.get("ANTHROPIC_AUTH_TOKEN") or "").strip()
    )
    model = (os.environ.get("ANTHROPIC_MODEL") or "").strip()
    env_model_defaulted = os.environ.get("CLAUDE_MODEL") or ""
    if not key_set:
        missing.append("ANTHROPIC_API_KEY/AUTH_TOKEN")
    if not base_url:
        missing.append("ANTHROPIC_BASE_URL")

    gateway_reachable: bool | None = None
    if base_url and key_set:
        gateway_reachable = _gateway_reachable(base_url)
        if not gateway_reachable:
            missing.append("gateway(TCP)")

    resolved_model = model or env_model_defaulted
    return {
        "agent_runtime_missing": missing,
        "agent_sdk_importable": sdk_importable,
        "claude_cli_path": claude_path,
        "claude_pinned_exe": claude_pinned or None,
        "claude_version": claude_version,
        "node_cli_path": node_path,
        "anthropic_base_url": base_url or None,
        "anthropic_key_set": key_set,
        "anthropic_model": model or None,
        "gateway_reachable": gateway_reachable,
        "model_defaulted_sonnet": not resolved_model,
        "vllm_disable_usage_stats": bool(
            (os.environ.get("VLLM_DISABLE_USAGE_STATS") or "").strip()
        ),
    }


def _claude_cli_version(claude_path: str | None) -> str | None:
    """入：claude 可执行路径。出：``claude --version`` 首行；探不到为 None。

    只取首行做版本面（版本行恒在首），避免 stdout 尾部噪声干扰；探测命令
    起不来（OSError）按「CLI 不可用」处理，返回 None 而非抛——事实探不到
    不是任务失败，与本模块其余探针同款。
    """
    if not claude_path:
        return None
    try:
        completed = subprocess.run(
            [claude_path, "--version"],
            capture_output=True,
            text=True,
            timeout=CLAUDE_SMOKE_TIMEOUT_SEC,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    first = (completed.stdout or "").strip().splitlines()
    return first[0].strip() if first else None


def _gateway_reachable(base_url: str) -> bool:
    """入：网关 base URL。出：TCP 层能否连上。

    只验 TCP 可达（网关活不活着是运维面），不发 HTTP 也不带凭据——预检的
    职责是把「连不上会在 KERNEL spawn 才炸」这件事提前拦下，不是代理网关
    的健康检查。URL 无端口时按 scheme 补缺省（http=80/https=443）。
    """
    try:
        parsed = urllib.parse.urlsplit(base_url)
        host = parsed.hostname or ""
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError:
        return False
    if not host:
        return False
    try:
        with socket.create_connection((host, port), timeout=GATEWAY_PROBE_TIMEOUT_SEC):
            return True
    except OSError:
        return False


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

    if resolved.get("deployment") is not None:
        from domain_agents.common.model_service import DeploymentManager, PlanError
        try:
            snapshot = DeploymentManager(deps.run_dir / "baseline" / "deployment").probe(resolved["deployment"])
        except (PlanError, OSError, ValueError) as exc:
            return failed(f"逐目标部署环境检查失败：{exc}", ERROR_ENVIRONMENT)
        nodes = snapshot["nodes"]
        compute = [nodes[n["id"]] for n in snapshot["deployment"]["nodes"] if n["cards"]]
        missing = [key + ":" + name for key, n in nodes.items() for name in n["tools_missing"]]
        missing += [n["id"] + ":torch_npu" for n in snapshot["deployment"]["nodes"]
                    if n["cards"] and not nodes[n["id"]]["torch_npu_available"]]
        connectivity_failures = [
            {
                "from": key,
                "to": peer_id,
                "host": info.get("host"),
                "method": info.get("method"),
                "error": info.get("error") or "unreachable",
            }
            for key, n in nodes.items()
            for peer_id, info in (n.get("peer_connectivity") or {}).items()
            if isinstance(info, dict) and info.get("reachable") is False
        ]
        model_paths_exist = all(n["model_path_exists"] for n in compute)
        deployment = resolved.get("deployment") or {}
        deployment_nodes = deployment.get("nodes") or []
        # 多机 PD 的目标路径由目标侧在部署时准备；预检只记录事实，不阻断。
        model_path_pending = (deployment.get("mechanism") == "pd_disaggregated"
                              and len(deployment_nodes) > 1
                              and not model_paths_exist)
        report = {"deployment": True, "nodes": nodes,
                  "model_path_exists": model_paths_exist or model_path_pending,
                  "model_path_pending": model_path_pending,
                  "tools_missing": missing,
                  "tools_available": not missing,
                  "port_available": all(all(n["ports"].values()) for n in nodes.values()),
                  "node_connectivity_ok": not connectivity_failures,
                  "node_connectivity_failures": connectivity_failures,
                  "target_torch_npu_available": all(n["torch_npu_available"] for n in compute),
                  "torch_npu_available": all(n["torch_npu_available"] for n in compute),
                  "torch_npu_python": None, "torch_npu_probed": [],
                  "dataset": params.get("dataset"), "dataset_present": bool(params.get("dataset")) and Path(params["dataset"]).is_file(),
                  "profiler_enabled": profiler_enabled(resolved),
                  **_probe_msprof_env(),
                  **_probe_hyperparam_env(),
                  **_probe_cannbot_env(context),
                  **agent_runtime_facts()}
        output_path = deps.run_dir / PREFLIGHT_REPORT_REL_PATH
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        # Freeze discovered Docker IDs into the only launch recipe, before baseline.
        # 同时记录每台节点容器探到的 hostname：self 节点允许不带容器 ID，
        # 多节点 PD 靠它识别“控制进程所在的容器”。
        probe_hosts = {key: str((value or {}).get("hostname") or "").strip()
                       for key, value in nodes.items()}
        probe_hosts = {key: value for key, value in probe_hosts.items() if value}
        resolved = {**resolved, "deployment": snapshot["deployment"],
                    "deployment_probe_hosts": probe_hosts}
        (deps.run_dir / RESOLVED_REL_PATH).write_text(json.dumps(resolved, indent=2), encoding="utf-8")
        return succeeded(artifacts=[artifact(PREFLIGHT_REPORT_REL_PATH, "preflight_report"),
                                    artifact(RESOLVED_REL_PATH, "resolved_config")], metrics=report)

    model_path = str(resolved.get("model_path") or "")
    # 显式传入的空列表表示"不核对工具"，不得被默认值取代，故按"是否为 None"判断缺省
    raw_tools = params.get("tools")
    tools = tuple(REQUIRED_TOOLS if raw_tools is None else raw_tools)
    port = int(resolved.get("port") or 0)

    missing_tools = [name for name in tools if shutil.which(name) is None]
    dataset = params.get("dataset")

    # 可选的软件版本探测：控制面与模型可能使用不同解释器。
    # 未发现时版本记 unknown，不要求本地具备画像解析环境。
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
        "node_connectivity_ok": True,
        "node_connectivity_failures": [],
        "npu_devices": resolved.get("npu_devices"),
        "profiler_enabled": profiler_enabled(resolved),
        "torch_npu_python": npu_python,
        "torch_npu_available": npu_python is not None,
        "torch_npu_probed": npu_probed,
        **_probe_msprof_env(),
        **_probe_hyperparam_env(),
        **_probe_cannbot_env(context),
        **agent_runtime_facts(),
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

    S2a 收编（S1 档承诺的「两份并存到接线刀归一」）：判定体单源在
    :func:`executors.probe.port_bind_available`，此处仅委托——预检（PF-5）与
    五查（查3）用同一份判据，两份并存才会漂。
    """
    return port_bind_available(port)


def _shebang_python(path: str) -> str | None:
    """出：可执行文件 shebang 指向的解释器；非脚本或不可读时为 None。"""
    try:
        first = Path(path).read_bytes()[:256].decode("utf-8", "replace").splitlines()[0].strip()
    except (OSError, IndexError):
        return None
    if not first.startswith("#!"):
        return None
    parts = first[2:].strip().split()
    if not parts:
        return None
    interpreter = parts[0]
    if os.path.basename(interpreter) == "env":
        interpreter = next((item for item in parts[1:] if not item.startswith("-")), "")
    return interpreter or None


def _same_python(candidate: str, expected: str) -> bool:
    """出：两个解释器路径是否指向同一个可执行文件。"""
    resolved = candidate if os.path.isabs(candidate) else shutil.which(candidate)
    if not resolved:
        return False
    try:
        return Path(resolved).resolve() == Path(expected).resolve()
    except OSError:
        return False


def _environment_contract(resolved: dict[str, Any]) -> dict[str, Any]:
    """核对 ``environment/2`` 的两入口契约，返回可落盘的检查事实。

    这里只查事实，不抛错：PF-7 读这些字段决定是否放行。检查覆盖
    ``unverified``、两入口是否存在且互不相同、``cli_runtime`` 是否就是当前
    控制进程，以及 PATH 上 ``deploy-eval-v2`` 是否属于 ``cli_runtime``。
    """
    environment = resolved.get("environment") if isinstance(resolved.get("environment"), dict) else {}
    profiles = environment.get("profiles") if isinstance(environment.get("profiles"), dict) else {}
    if not profiles:
        return {
            "environment_contract_ok": False,
            "environment_contract_issues": ["environment/2 profiles 未声明"],
            "environment_unverified": [],
            "cli_runtime_python": None,
            "aisbench_env_python": None,
            "cli_runtime_matches_controller": False,
            "environment_entries_distinct": False,
            "deploy_eval_v2_path": None,
            "deploy_eval_v2_matches_cli_runtime": False,
        }
    cli = str((profiles.get("cli_runtime") or {}).get("python") or "").strip()
    aisbench = str((profiles.get("aisbench_env") or {}).get("python") or "").strip()
    unverified = list(environment.get("unverified") or [])
    issues: list[str] = []
    if unverified:
        issues.append("unverified: " + ",".join(map(str, unverified)))
    if not cli:
        issues.append("envs.cli_runtime.python 未声明")
    if not aisbench:
        issues.append("envs.aisbench_env.python 未声明")
    cli_matches = bool(cli) and _same_python(cli, sys.executable)
    if cli and not cli_matches:
        issues.append(f"cli_runtime 与控制进程不一致: {cli!r} != {sys.executable!r}")
    distinct = bool(cli) and bool(aisbench) and not _same_python(cli, aisbench)
    if cli and aisbench and not distinct:
        issues.append("cli_runtime 与 aisbench_env 不能是同一环境")
    deploy_eval = shutil.which("deploy-eval-v2")
    deploy_eval_matches = False
    if not deploy_eval:
        issues.append("deploy-eval-v2 不在 PATH")
    elif cli:
        interpreter = _shebang_python(deploy_eval)
        if not interpreter:
            issues.append(f"deploy-eval-v2 无可解析 shebang: {deploy_eval}")
        elif not _same_python(interpreter, cli):
            issues.append(f"deploy-eval-v2 shebang {interpreter!r} 不属于 cli_runtime")
        else:
            deploy_eval_matches = True
    return {
        "environment_contract_ok": not issues,
        "environment_contract_issues": issues,
        "environment_unverified": unverified,
        "cli_runtime_python": cli,
        "aisbench_env_python": aisbench,
        "cli_runtime_matches_controller": cli_matches,
        "environment_entries_distinct": distinct,
        "deploy_eval_v2_path": deploy_eval,
        "deploy_eval_v2_matches_cli_runtime": deploy_eval_matches,
    }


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
    路径**传给检查脚本，并随报告落盘。
    """
    params: dict[str, Any] = context.task.params
    resolved = params.get("resolved") or _load_resolved(deps) or {}
    if not isinstance(resolved, dict):
        resolved = {}
    env_cmd, configured = aisbench_env(resolved, params)
    aisbench_profile = ((resolved.get("environment") or {}).get("profiles") or {}).get("aisbench_env") or {}
    explicit_ais_bench = aisbench_profile.get("aisbench")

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
    if explicit_ais_bench:
        # 显式 tester 可执行文件优先，检查脚本不再依赖 PATH 查找。
        args += ["--ais-bench", str(explicit_ais_bench)]
    # 探到的优先；一个都没探到时退回配置值（可能需要 env_cmd 激活后才可见），
    # 仍为空则不传，由检查脚本自行处置并在报告里说明
    chosen = interpreter or configured
    if chosen:
        args += ["--python", chosen]
    # 报告走文件面（152906 定谳）：usercustomize 在 site 阶段 import vllm
    # 会向 stdout 打横幅——stdout 整体 json.loads 的口径冻结面被污染。
    # 报告落文件后从文件读（ScriptRunner.run 的 output_path 面），stdout
    # 只留日志面。
    args += ["--output", str(deps.run_dir / AISBENCH_ENV_REPORT_REL_PATH)]

    result = deps.scripts.run(
        BENCHMARK_SKILL,
        "check_aisbench_env.py",
        args,
        timeout_sec=params.get("timeout_sec", 300),
        log_path=deps.run_dir / PREFLIGHT_LOG_REL_PATH,
        output_path=deps.run_dir / AISBENCH_ENV_REPORT_REL_PATH,
    )
    ok = result.ok
    gpqa_dir = (resolved.get("aisbench_args") or {}).get("gpqa_dataset_dir")
    gpqa_ready = isinstance(gpqa_dir, str) and bool(gpqa_dir.strip()) and (
        Path(gpqa_dir).expanduser() / "gpqa_diamond.csv"
    ).is_file()
    # 结果并入预检报告，使 PF-7 门禁可以消费它——只记事实不作判断，与本模块其余
    # 检查一致。解释器与候选一并落盘：PF-7 不通过时，第一个要问的就是"查的是哪个
    # python"，而这个事实事后无法复原。
    contract = _environment_contract(resolved)
    _merge_preflight_report(
        deps,
        {
            "aisbench_env_ok": ok,
            "aisbench_python": chosen,
            "aisbench_probed": probed,
            "aisbench_env_cmd": env_cmd,
            "gpqa_dataset_present": gpqa_ready,
            **contract,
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
                "environment_contract_ok": contract["environment_contract_ok"],
                "environment_contract_issues": contract["environment_contract_issues"],
                "detail": result.error_summary(),
            },
        )
    # 量具口径冻结（环境核对通过＝版本可钉）：resolved → 上游名翻译 →
    # run 根落 bench_spec.json。brief 的 bench_protocol 引用它，各域同引
    # 同 hash。版本取自检查报告的 package_version（脚本探测的装机包版本），
    # 报告不给版本＝任务失败（fail-closed：spec 钉不住版本就不冻）。
    # 取数面（152906 定谳）：报告走文件面（--output），stdout 被环境横幅
    # 污染过——文件读不到/解析不了时退回 stdout 清洗面（_clean_output 同
    # 款噪声清单），两面都拿不到才 fail-closed。
    tool_version: str | None = None
    report: dict[str, Any] | None = None
    if result.output is not None:
        report = result.output if isinstance(result.output, dict) else None
    if report is None and result.stdout:
        try:
            report = json.loads(result.stdout)
        except json.JSONDecodeError:
            report = None
    if report is not None:
        probed_version = report.get("package_version")
        if isinstance(probed_version, str) and probed_version.strip():
            tool_version = probed_version.strip()
    if tool_version is None:
        return failed(
            "基准口径 spec 冻结失败：检查报告未给出 ais-bench-benchmark 的"
            " package_version——spec 的 tool_version 无从钉住，量具口径不能冻结"
            "（报告面：文件缺/解析失败+stdout 污染）",
            ERROR_ENVIRONMENT,
        )
    if resolved.get("deployment") is not None:
        from tuner.executors.aisbench_pd import validate_recipe

        try:
            validate_recipe(resolved)

            if not shutil.which("deploy-eval-v2"):
                raise ValueError("deploy-eval-v2 不在 PATH；请在开跑前装好，run 内不安装")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return failed(f"无法用 AISBench 部署冻结的 PD 配方：{exc}", ERROR_CONTRACT)
    try:
        spec_path = bench_spec.freeze(resolved, deps.run_dir, tool_version)
    except ValueError as exc:
        return failed(f"基准口径 spec 冻结失败：{exc}", ERROR_ENVIRONMENT)
    return succeeded(
        artifacts=[
            artifact(PREFLIGHT_REPORT_REL_PATH, "preflight_report"),
            artifact(bench_spec.SPEC_REL.as_posix(), "bench_spec"),
        ],
        metrics={
            "aisbench_env_ok": True,
            "aisbench_python": chosen,
            "environment_contract_ok": contract["environment_contract_ok"],
            "environment_contract_issues": contract["environment_contract_issues"],
            "bench_spec_version": tool_version,
            "bench_spec_path": spec_path.name,
        },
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
    resolved = _load_resolved(deps) or {}
    if resolved.get("deployment") is not None:
        # Local health belongs to the benchmark client. Use the same per-target
        # observations as world checks and expose missing target metrics honestly.
        world = _read_json(deps.run_dir / "state/world_checks.json") or {}
        observed = (world.get("cards") or {}).get("nodes", {})
        nodes = {}
        for node in resolved["deployment"]["nodes"]:
            if not node["cards"]:
                continue
            devices = (observed.get(node["id"]) or {}).get("devices", [])
            values = {}
            for source, key, combine in (("temp_c", "npu_temp_max_c", max),
                                         ("hbm_used_mb", "npu_hbm_used_mb", sum)):
                readings = [d[source] for d in devices if isinstance(d.get(source), (int, float))]
                if len(readings) == len(node["cards"]):
                    values[key] = combine(readings)
            nodes[node["id"]] = {"host": node["host"], "cards": node["cards"], "values": values,
                "unknown": [t.key for t in envsnap.TOLERANCES if t.key not in values]}
        payload = {"captured_at": payload["captured_at"], "phase": payload["phase"],
                   "values": {}, "unknown": [t.key for t in envsnap.TOLERANCES], "nodes": nodes,
                   "note": "target metrics are per node; controller health is not model-server health"}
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


def versions(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """落一份软件版本快照：torch_npu / vllm / vllm-ascend / CANN / 候选侧 Python。

    入：``context.task.params`` 支持 ``resolved``（已解析配置，缺省时从
    ``baseline/resolved.json`` 读取）、``torch_npu_python``（显式解释器，缺省时
    从 ``baseline/preflight_report.json`` 读取 PF-9 已探到的那份，不重新探测）。
    出：产物为 ``baseline/env_versions.json``；采不到的项落入 ``unknown``，
    **不判失败**——与 :func:`envsnap.capture` 同一手法，"这次没采到"本身是
    环境诚实度的一部分。本产物不被任何 PF 门禁消费，缺项不阻塞发车，只阻塞
    复盘时"结论在哪份环境上得出"这个问题的可答性（真机 27B 教训：toolkit
    版本、libopapi 构成这类事实此前全靠执行窗临场手探，不在任何 run 产物里）。

    **只读探测，无子进程以外的副作用**：torch_npu/vllm/vllm-ascend 走已探到的
    解释器 ``import``；vllm-ascend 额外读仓库 HEAD——调优期间该仓源码持续被
    本 run 编辑，pip 包版本号在那期间通常不变（未重新打包），commit 才是"这次
    测量读数对应哪份编辑"的真实锚；CANN 走既有 ``resolve_cann_version.py``。
    """
    params: dict[str, Any] = context.task.params
    resolved = params.get("resolved") or _load_resolved(deps)
    if not isinstance(resolved, dict):
        resolved = {}

    if resolved.get("deployment") is not None:
        snapshot_path = deps.run_dir / "baseline/deployment/preflight.json"
        try:
            snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
            compute_nodes = {n["id"] for n in snapshot["deployment"]["nodes"] if n["cards"]}
            rows = {key: row["versions"] for key, row in snapshot["nodes"].items() if key in compute_nodes}
            keys = ("vllm_version", "vllm_ascend_version", "torch_npu_version", "cann_version")
            values = {key: next(iter({row.get(key, "unknown") for row in rows.values()}))
                      if len({row.get(key, "unknown") for row in rows.values()}) == 1 else "heterogeneous"
                      for key in keys}
            payload = {"captured_at": datetime.now(timezone.utc).isoformat(), "values": values,
                       "nodes": snapshot["nodes"], "unknown": [key for key, value in values.items() if value == "unknown"]}
        except (OSError, ValueError, KeyError) as exc:
            return failed(f"缺逐目标环境快照：{exc}", ERROR_ENVIRONMENT)
        output = deps.run_dir / VERSIONS_REL_PATH
        output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return succeeded(artifacts=[artifact(VERSIONS_REL_PATH, "env_versions")], metrics={"nodes": len(rows)})

    interpreter = params.get("torch_npu_python") or _preflight_interpreter(deps)

    values: dict[str, Any] = {}
    unknown: list[str] = []

    if interpreter:
        values["npu_interpreter"] = interpreter
        for module, key in (
            ("torch_npu", "torch_npu_version"),
            ("vllm", "vllm_version"),
            ("vllm_ascend", "vllm_ascend_version"),
        ):
            version = _probe_module_version(deps, interpreter, module)
            if version is not None:
                values[key] = version
            else:
                unknown.append(key)
    else:
        unknown += [
            "npu_interpreter",
            "torch_npu_version",
            "vllm_version",
            "vllm_ascend_version",
        ]

    vllm_ascend_root = resolved.get("vllm_ascend_root")
    if vllm_ascend_root:
        commit = _repo_head(deps, vllm_ascend_root)
        if commit:
            values["vllm_ascend_commit"] = commit
        else:
            unknown.append("vllm_ascend_commit")
    else:
        unknown.append("vllm_ascend_commit")

    cann = _probe_cann_version(deps)
    if cann:
        for key in ("cann_version", "cann_path", "soc_family"):
            if cann.get(key):
                values[key] = cann[key]
            else:
                unknown.append(key)
    else:
        unknown += ["cann_version", "cann_path", "soc_family"]

    payload = {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "values": values,
        "unknown": unknown,
    }
    output = deps.run_dir / VERSIONS_REL_PATH
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    rel = output.relative_to(deps.run_dir).as_posix()
    return succeeded(
        artifacts=[artifact(rel, "env_versions")],
        metrics={"sampled": len(values), "unknown": len(unknown)},
        evidence=[{"path": rel, "fields": ["values"]}],
    )


def _load_preflight_report(deps: ExecutorDeps) -> dict[str, Any] | None:
    """入：``deps`` 共用依赖。出：``baseline/preflight_report.json`` 的内容；
    不可读时为 None。"""
    return _read_json(deps.run_dir / PREFLIGHT_REPORT_REL_PATH)


def _preflight_interpreter(deps: ExecutorDeps) -> str | None:
    """出：预检已探到并落盘的模型环境解释器路径；未探到或报告缺失
    时为 None。

    **不重新探测**：预检已经做过这件事，重探会多起一次子进程且与预检用的不是
    同一次判定——与 :func:`envsnap.capture` 复用健康采样读数同一条纪律。
    """
    report = _load_preflight_report(deps)
    if not isinstance(report, dict):
        return None
    value = report.get("torch_npu_python")
    return str(value) if value else None


def _probe_module_version(
    deps: ExecutorDeps, interpreter: str, module: str
) -> str | None:
    """入：``interpreter`` 解释器路径、``module`` 模块名。出：该模块的
    ``__version__``；模块不存在、无该属性或探测失败时为 None。

    190900 雷 4 定谳的两处加固：①timeout 60→300——usercustomize（GDN 补线
    刀 v2）使每次解释器启动都完整 import vllm 全链（115 单核实测 27.6s 启动
    税），import vllm_ascend 这类重模块在税后余量极薄，60s 赌运气；②解析改
    为**取含版本语义的末行**而非盲取末行——vllm_ascend 的 INFO 启动横幅
    （plugin 激活等）会进 stdout，盲取末行拿到的是横幅文本，"unknown" 就是
    这么一路写进 identity 版本面的。
    """
    code = f"import {module} as _m; print(getattr(_m, '__version__', '') or 'unknown')"
    result = deps.scripts.run_command([interpreter, "-c", code], timeout_sec=300.0)
    if not result.ok:
        return None
    lines = [
        line.strip()
        for line in (result.stdout or "").splitlines()
        if line.strip() and not line.strip().startswith(("INFO ", "`"))
        and not line.strip().startswith("WARNING:gdn_patch_rewire")
    ]
    return lines[-1] if lines else None


def _repo_head(deps: ExecutorDeps, repo: str) -> str | None:
    """入：``repo`` 代码仓根路径。出：当前 HEAD 短提交号；非 git 仓或探测失败时
    为 None。
    """
    result = deps.scripts.run_command(
        ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], timeout_sec=30.0
    )
    if not result.ok:
        return None
    text = (result.stdout or "").strip()
    return text or None


def _probe_cann_version(deps: ExecutorDeps) -> dict[str, Any] | None:
    """出：本机 CANN 版本信息（``cann_version``/``cann_path``/``soc_family``）；
    探测失败（未装 CANN、脚本不存在）时为 None。

    timeout 30→120（190900 雷 4 定谳）：脚本自身逻辑只占 ~1.7s，但
    usercustomize（GDN 补线刀 v2）的**解释器启动税**（每次 python 启动完整
    import vllm 全链，115 单核实测 27.6s）把整次调用顶到 29.3s——30s 线赌
    运气，超时返回 None → unknown 三键 → brief 版本门 fail-closed → run
    crashed。120s = 税的 4 倍余量。
    """
    result = deps.scripts.run(
        REBUILD_SKILL,
        RESOLVE_CANN_SCRIPT,
        ["--json"],
        timeout_sec=120.0,
        log_path=deps.run_dir / PREFLIGHT_LOG_REL_PATH,
    )
    if not result.ok:
        return None
    # 解析面剥离(204150 复检定谳):3.12.13 侧启动税横幅(usercustomize 经
    # site 阶段 import vllm 打的 INFO 5 行)随 stdout 一起被 capture——整体
    # json.loads 必炸(JSONDecodeError)→ None → unknown 三键,与雷 1 报告级
    # 同族。噪声形态清单与 _probe_module_version(6e8272a1)同款。
    lines = [
        line.strip()
        for line in (result.stdout or "").splitlines()
        if line.strip()
        and not line.strip().startswith(("INFO ", "`"))
        and not line.strip().startswith("WARNING:gdn_patch_rewire")
    ]
    try:
        data = json.loads(chr(10).join(lines))
    except (json.JSONDecodeError, TypeError):
        return None
    return data if isinstance(data, dict) else None


def register(registry: Any, deps: ExecutorDeps) -> None:
    """入：``registry`` 执行器注册表、``deps`` 共用依赖。出：无（登记本模块的动作）。"""
    registry.register("env.resolve", lambda ctx: resolve(ctx, deps))
    registry.register("env.preflight_check", lambda ctx: preflight_check(ctx, deps))
    registry.register("env.check_aisbench", lambda ctx: check_aisbench(ctx, deps))
    registry.register("env.snapshot", lambda ctx: env_snapshot(ctx, deps))
    registry.register("env.versions", lambda ctx: versions(ctx, deps))
