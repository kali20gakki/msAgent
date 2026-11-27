"""把 ``baseline/resolved.json`` 的起服配方翻译成 AISBench 的 ``deploy_and_eval`` 派单。

**为什么要有这一层**：模型起服改由 AISBench（``deploy-eval-v2``）承担后，起服参数
不再以 ``serve_command`` 这条扁平 argv 直接交给 ``Popen``，而是要走 AISBench 的
结构化 ``top_input``。本模块只做翻译，不起服、不连现场、不改任何冻结事实：

- ``serve_command`` 是 :func:`resolve_e2e_config.build_serve_command` 拼出来的，
  结构完全已知（固定 12 个旗标 + 可选 profiler + ``extra_serve_args``），所以
  这里按**已知结构**反向拆解，不写通用 argv 解析器；
- AISBench 的 ``top_input`` 校验（``validate-top-input``）会拒绝 ``--host`` /
  ``--port`` / ``--served-model-name`` / ``--tensor-parallel-size`` 出现在
  ``instances[].args`` 里（它们由 ``network`` / ``ports`` / ``model.served_name`` /
  ``len(devices)`` 派生），所以这四项必须拆出去；
- ``extra_serve_args`` 里若出现这四个被管理的旗标，**拒绝翻译**而不是静默丢弃：
  用户显式写了却没生效，比报错更糟。

翻译后的派单与 :mod:`tuner.executors.aisbench_baseline` 现有的 ``eval_only`` 派单
共用同一套 ``top-input/2`` 契约，只是 ``action`` 从 ``eval_only`` 翻成
``deploy_and_eval``。

**与旧起服 argv 的已知差异（经 AISBench 真实编译器逐 flag 对照，见
``tests/tuner/test_aisbench_deploy.py``）**：

1. ``--host``：旧路径绑 ``127.0.0.1``；AISBench 在 ``preserve_reference`` 下
   强制 ``--host`` = ``network.ip``（容器 IP），并把 ``HCCL_IF_IP`` /
   ``VLLM_HOST_IP`` / ``*_SOCKET_IFNAME`` 一并绑到该地址——这是它 PD 场景的
   设计前提，不允许 loopback。**评测客户端的 ``aisbench_args.host`` 必须同步
   指向同一地址**，否则 self 容器下 loopback 连不到监听容器 IP 的服务。
2. ``HCCL_IF_BASE_PORT``：旧路径不设（vllm 自选）；AISBench 要求显式给、缺省
   64023，并做端口占用探测。
3. 其余 10 个 flag 与 ``ASCEND_RT_VISIBLE_DEVICES`` **逐项等价**；本模块把
   ``enable_cache_reset_api`` 置 False，避免 AISBench 注入 ``VLLM_SERVER_DEV_MODE=1``。
"""

from __future__ import annotations

import copy
import json
import re
from typing import Any

__all__ = [
    "DEFAULT_HCCL_BASE_PORT",
    "GENERATED_ARGS",
    "TRUSTED_MODEL_ID",
    "TranslateError",
    "to_plan",
    "translate",
    "validate",
]

# AISBench 从结构派生、禁止出现在 ``instances[].args`` 里的旗标（与
# ``deploy_eval_v2.top_input.GENERATED_ARGS`` 同一词表——两处必须一致，由
# 契约测试钉住）。
GENERATED_ARGS = frozenset({"host", "port", "served-model-name", "kv-transfer-config", "tensor-parallel-size"})

# ``deployment.model.id`` 只允许 ``^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$``，而模型路径
# 带斜杠和点号，所以固定用一个安全别名；真实路径进 ``nodes.<n>.model_paths``。
TRUSTED_MODEL_ID = "model"

# HCCL 基端口：AISBench derivation.md 的缺省值。
DEFAULT_HCCL_BASE_PORT = 64023
# 就绪等待/冒烟/依赖检查/空闲期限（秒）。启动窗口由调用方按模型体量传入。
DEFAULT_STARTUP_TIMEOUT_SEC = 900
DEFAULT_SMOKE_TIMEOUT_SEC = 120
DEFAULT_DEPENDENCY_TIMEOUT_SEC = 120
DEFAULT_IDLE_TIMEOUT_SEC = 900


class TranslateError(ValueError):
    """翻译失败：resolved.json 缺关键字段或含无法表达的内容。"""


def _flag_name(key: str) -> str:
    """resolved 的 ``serve_args`` 键（下划线）→ CLI 旗标名（连字符）。"""
    return key.replace("_", "-")


def _coerce(value: Any) -> Any:
    """``build_serve_command`` 把所有值都 ``str()`` 了；这里按 JSON 原型还原。

    布尔 → ``--key`` / ``--no-key``；数字按原类型；其余保持字符串。
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value
    text = str(value)
    if text.lower() in ("true", "false"):
        return text.lower() == "true"
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def _parse_extra_args(extra: list[Any], *, reject_duplicates: bool = False) -> dict[str, Any]:
    """把 ``extra_serve_args`` 列表拆成 ``{旗标名: 值}``。

    支持 ``--k v``、``--k=v``、裸开关 ``--k``、``--no-k`` 四种形态；JSON 字串
    尝试解析成对象（``--compilation-config '{"..."}'`` 形）。裸开关后面跟的
    ``--x`` 不会被当成它的值。
    """
    result: dict[str, Any] = {}
    index = 0
    while index < len(extra):
        item = str(extra[index])
        if not item.startswith("--"):
            raise TranslateError(f"extra_serve_args 含无法识别的项（应以 -- 开头）：{item!r}")
        body = item[2:]
        if "=" in body:
            name, raw = body.split("=", 1)
            index += 1
        elif index + 1 < len(extra) and not str(extra[index + 1]).startswith("--"):
            name, raw = body, str(extra[index + 1])
            index += 2
        else:
            name, raw = body, None
            index += 1
        name = name.lstrip("-")
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name):
            raise TranslateError(f"extra_serve_args 含非法旗标名：{name!r}")
        negative = name.startswith("no-") and raw is None
        name = name[3:] if negative else name
        if reject_duplicates and name in result:
            raise TranslateError(f"重复旗标无法无损转换：--{name}")
        if negative:
            result[name] = False
            continue
        if raw is None:
            result[name] = True
            continue
        try:
            result[name] = json.loads(raw)
        except json.JSONDecodeError:
            result[name] = raw
    return result


def serve_args_source(resolved: dict[str, Any]) -> Any:
    """出：resolved 里的结构化 ``serve_args`` 段（缺席时 None）。"""
    return resolved.get("serve_args")


def _serve_args(resolved: dict[str, Any]) -> dict[str, Any]:
    """出：``launch.args``（不含 AISBench 派生的四项）。

    优先读 ``resolved["serve_args"]``（结构化、带类型）；``resolved`` 只有
    ``serve_command`` 时退回从 argv 拆。
    """
    args: dict[str, Any] = {}
    serve_args = serve_args_source(resolved)
    if isinstance(serve_args, dict):
        for key, value in serve_args.items():
            args[_flag_name(key)] = _coerce(value)
    else:
        # 旧 run 形态：只有扁平 argv。除 AISBench 派生的四项外，其余旗标照搬
        for flag, after in _argv_pairs(resolved.get("serve_command")):
            if flag in GENERATED_ARGS:
                continue
            args[flag] = _coerce(after) if after is not None else True
    args.pop("tensor-parallel-size", None)
    return args


def _argv_pairs(argv: Any) -> list[tuple[str, str | None]]:
    """扁平 argv → ``[(旗标名, 值或 None)]``；非 ``--`` 项归属前一个旗标。"""
    pairs: list[tuple[str, str | None]] = []
    for item in list(argv or []):
        text = str(item)
        if text.startswith("--"):
            if "=" in text:
                name, raw = text[2:].split("=", 1)
                pairs.append((name.lstrip("-"), raw))
            else:
                pairs.append((text[2:].lstrip("-"), None))
        elif pairs and pairs[-1][1] is None:
            pairs[-1] = (pairs[-1][0], text)
    return pairs


def _profiler_arg(resolved: dict[str, Any]) -> dict[str, Any] | None:
    """出：``--profiler-config`` 的对象形态；未启用时 None。

    路径**原样透传**、不经 ``Path`` 归一：目标是 Linux 容器，控制面在 Windows
    上跑时 ``str(Path(...))`` 会把分隔符翻成反斜杠。
    """
    if not resolved.get("with_profiler_config"):
        return None
    output_dir = str(resolved.get("profiler_output_dir") or "./model_profiler/e2e_pf")
    return {
        "profiler": "torch",
        "torch_profiler_dir": output_dir,
        "torch_profiler_with_stack": False,
        "torch_profiler_with_memory": False,
    }


def translate(resolved: dict[str, Any], *, task_id: str, site: dict[str, Any]) -> dict[str, Any]:
    """出：AISBench ``deploy_and_eval`` 的 ``top_input``（未含 evaluation 段）。

    入：``resolved`` 已解析配置；``task_id`` 派单身份；``site`` 现场事实，须含
    ``container_id``（64 位十六进制）、``ip``、``interface``、``python``（节点
    解释器绝对路径）、``work_root``（容器内可写根）、``guard_root``、
    ``machine_id``。

    ``evaluation`` 段由 :func:`tuner.executors.aisbench_baseline._request` 按
    评测模式补齐——同一份派单契约、同一个组装点。
    """
    required = ("container_id", "ip", "interface", "python", "work_root", "guard_root",
                "machine_id", "deliverables_dir")
    for key in required:
        if not str(site.get(key) or "").strip():
            raise TranslateError(f"现场事实缺 {key}，无法组装 AISBench 部署派单")
    if resolved.get("deployment") is not None:
        raise TranslateError("单机适配器不接收 deployment；PD 配方由 aisbench_pd.prepare 转换")
    serve_command = resolved.get("serve_command")
    if not isinstance(serve_args_source(resolved), dict) and (
        not isinstance(serve_command, list) or len(serve_command) < 3
    ):
        raise TranslateError("resolved 既无结构化 serve_args 也无 serve_command，无法翻译起服配方")
    port = int(resolved.get("port") or 0)
    if port <= 0:
        raise TranslateError("resolved.port 非法")
    served = str(resolved.get("served_model_name") or "").strip()
    if not served:
        raise TranslateError("resolved.served_model_name 缺失")
    devices = [int(v) for v in str(resolved.get("npu_devices") or "").split(",") if v.strip() != ""]
    if not devices:
        raise TranslateError("resolved.npu_devices 缺失")
    tp = int(resolved.get("tensor_parallel_size") or len(devices))
    if tp != len(devices):
        raise TranslateError(
            f"tensor_parallel_size={tp} 与 npu_devices 数量 {len(devices)} 不一致——AISBench 按 devices 派生 TP"
        )
    if not re.fullmatch(r"[a-f0-9]{64}", str(site["container_id"])):
        raise TranslateError("container_id 必须是 64 位小写十六进制的完整容器 ID")
    if not re.fullmatch(r"[a-f0-9]{32}", str(site["machine_id"])):
        raise TranslateError("machine_id 必须是 32 位小写十六进制")

    args = _serve_args(resolved)
    extra = _parse_extra_args(list(resolved.get("extra_serve_args") or []))
    clash = sorted(set(extra) & GENERATED_ARGS)
    if clash:
        raise TranslateError(
            f"extra_serve_args 含 AISBench 由结构派生的旗标 {clash}——它们由 devices/ports/"
            "model.served_name 决定，请改用 e2e_config.yaml 的对应字段，不要写在 extra_serve_args 里"
        )
    args.update(extra)
    profiler = _profiler_arg(resolved)
    if profiler is not None:
        args.setdefault("profiler-config", profiler)
    if "max-model-len" not in args and "max_model_len" not in args:
        raise TranslateError("起服参数缺 max-model-len：AISBench 用它校验上下文上限，不能省略")

    instance_id = "main"
    model_path = str(resolved.get("model_path") or "").strip()
    if not model_path:
        raise TranslateError("resolved.model_path 缺失，无法组装 model_paths")
    work_root = str(site["work_root"])
    return {
        "schema_version": "top-input/2",
        "task": {
            "id": task_id,
            "action": "deploy_and_eval",
            "control_node": "control",
            "on_idle": "keep_service",
        },
        "nodes": {
            "control": {
                "host": "local",
                "allowed_root": work_root,
                "guard_root": str(site["guard_root"]),
                "python": str(site["python"]),
                "authorization": {"preempt_other_processes": False, "create_work_root": True},
                "model_paths": {TRUSTED_MODEL_ID: model_path},
                "network": {"ip": str(site["ip"]), "interface": str(site["interface"])},
                "container": {"id": str(site["container_id"]), "self": True},
                "container_work_root": work_root,
            }
        },
        "deployment": {
            "id": task_id,
            "topology": "colocated",
            "model": {"id": TRUSTED_MODEL_ID, "served_name": served},
            "instances": [
                {
                    "id": instance_id,
                    "role": "mixed",
                    "node": "control",
                    "devices": devices,
                    "ports": {"http": port},
                    "args": args,
                }
            ],
            "endpoint": {"instance": instance_id, "port": "http"},
        },
        "deliverables": {"local_dir": str(site["deliverables_dir"])},
        "constraints": [],
    }


def to_plan(request: dict[str, Any], site: dict[str, Any], *, health_path: str = "/v1/models") -> tuple[dict[str, Any], dict[str, Any]]:
    """出：``(deploy-plan, deploy-bindings)``——``top_input`` 到冻结输入的投影。

    按 AISBench ``derivation.md`` 的派生表逐项落实，**不改任何用户给的值**：

    - ``instances[].node/devices`` → ``placement.{node,devices}``；
    - ``instances[].args`` → ``launch.args``，``launch`` 其余字段按角色固定
      （``program=vllm serve``、``preserve_reference=true``——不隐式加性能默认值，
      保住基线可比）；``checks`` 按 mixed 角色固定；
    - ``ports``：top_input 写真实端口基址，plan 写跨度宽度 ``1``；``hccl`` 自动
      补键，基址缺省 64023；
    - ``runtime``：任一节点带 ``container`` ⇒ ``existing_container``；
    - ``bindings.nodes.<n>``：``work_dir``←``allowed_root``、``network``/``ports``
      ←节点同名项、``container``/``container_work_root``/``guard_root``/``machine_id``
      逐字段投影；existing 模式**不写 mounts**；
    - ``policy.on_idle`` ← ``task.on_idle``；``on_failure`` 固定 ``release_owned``。

    ``launch.env.HCCL_IF_BASE_PORT`` 必须等于 bindings 的 ``hccl`` 值，故两处
    同源写入。
    """
    task = request["task"]
    node_id = task["control_node"]
    node = request["nodes"][node_id]
    deployment = request["deployment"]
    hccl_base = int(deployment.get("hccl_base_port") or DEFAULT_HCCL_BASE_PORT)

    instances = []
    for item in deployment["instances"]:
        role = item.get("role", "mixed")
        devices = list(item["devices"])
        # top_input 层禁止写 tensor-parallel-size（GENERATED_ARGS），但 plan 的
        # 语义校验按 ``launch.args['tensor-parallel-size']`` 核对 DP/TP/PCP 与
        # devices 数量是否匹配、缺省按 1 算——派生表说的「派生」正是指在这里
        # 按 ``len(devices)`` 写入。
        launch = {"program": "vllm serve", "preserve_reference": True,
                  "args": {**copy.deepcopy(item.get("args") or {}), "tensor-parallel-size": len(devices)},
                  "env": {"HCCL_IF_BASE_PORT": str(hccl_base)}}
        instances.append({
            "id": item["id"], "role": role,
            "placement": {"node": item["node"], "devices": devices},
            "launch": launch,
            "ports": {"http": 1, "hccl": 1},
            "checks": {"health": health_path, "prefix_cache_reset": "/reset_prefix_cache",
                       "metrics": "/metrics"},
        })
    plan = {
        "schema_version": "1.0", "task_id": task["id"], "intent": "deploy",
        "deployment": {
            "id": deployment["id"], "topology": deployment["topology"],
            "model": copy.deepcopy(deployment["model"]),
            "runtime": {"mode": "existing_container"},
            "instances": instances, "connections": {},
            "endpoint": {"instance": deployment["endpoint"]["instance"],
                         "port": deployment["endpoint"]["port"]},
        },
        "policy": {"idle_timeout_seconds": DEFAULT_IDLE_TIMEOUT_SEC,
                   "on_idle": task["on_idle"], "on_failure": "release_owned"},
        "execution": {
            "startup_timeout_seconds": int(deployment.get("startup_timeout_seconds") or DEFAULT_STARTUP_TIMEOUT_SEC),
            "smoke_timeout_seconds": DEFAULT_SMOKE_TIMEOUT_SEC,
            "dependency_timeout_seconds": DEFAULT_DEPENDENCY_TIMEOUT_SEC,
            "proxy_start_after_models_healthy": True,
            # 不注入 VLLM_SERVER_DEV_MODE=1：保持与旧起服argv 环境逐项等价——
            # 该变量只开放 /reset_prefix_cache，本流程不消费清缓存
            "enable_cache_reset_api": False,
            "max_retries": 0,
        },
        "unresolved": [],
    }
    ports = {item["id"]: {"http": int(deployment["instances"][i]["ports"]["http"]), "hccl": hccl_base}
             for i, item in enumerate(instances)}
    binding = {
        "host": node["host"], "work_dir": node["allowed_root"],
        "model_paths": copy.deepcopy(node["model_paths"]),
        "machine_id": str(site["machine_id"]),
        "guard_root": node["guard_root"],
        "container": copy.deepcopy(node["container"]),
        "container_work_root": node["container_work_root"],
        "deployments": {deployment["id"]: {"network": copy.deepcopy(node["network"]), "ports": ports}},
    }
    bindings = {"schema_version": "1.0", "task_id": task["id"], "nodes": {node_id: binding}}
    return plan, bindings


def validate(request: dict[str, Any]) -> dict[str, Any]:
    """用 AISBench 自带的 ``validate-top-input`` 核对派单；返回其报告。"""
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.top_input import validate as native

    return native(request)
