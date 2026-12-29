# -*- coding: utf-8 -*-
"""Gate 共用工具：定位 verify JSON、判断 MoE 结构。

设计意图：门禁只按约定读 `workdir/<name>_verify.json` 或观测里的 `<name>_verify_path`，
一旦 agent 把 JSON 写进子目录（例如 `evidence/smooth/smooth_verify.json`）就会读不到、
整个状态被 blocked，但原因只体现在门禁 reason 里，容易误判成“验证没通过”。
`resolve_verify` 在保持原有两种约定优先级的前提下，额外对 workdir 做一次唯一命中回退，
让“写对了内容、只是放深了一层”不再中断流程。
"""

import os


def resolve_verify(obs, workdir, obs_key, filename):
    """按优先级返回 verify JSON 路径；找不到时返回约定路径（让调用方报原始错误）。

    1. 观测显式指定的 `<obs_key>`（绝对路径优先，相对路径与 workdir 拼接）
    2. `workdir/<filename>`
    3. workdir 下递归搜索 `<filename>`，唯一命中则采用；多处命中则返回约定路径
    """
    specified = (obs or {}).get(obs_key) or ""
    if specified:
        if os.path.isabs(specified):
            return specified
        return os.path.join(workdir, specified)

    default_path = os.path.join(workdir, filename) if workdir else filename
    if os.path.exists(default_path):
        return default_path

    if not workdir or not os.path.isdir(workdir):
        return default_path

    hits = []
    for root, dirs, files in os.walk(workdir):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d != "__pycache__"]
        if filename in files:
            hits.append(os.path.join(root, filename))
    if len(hits) == 1:
        return hits[0]
    return default_path


def is_non_moe(config):
    """判断 config 是否**不含**路由专家。

    MoE 字段可能出现在顶层（文本模型），也可能嵌在 VLM 的 text_config /
    llm_config / language_config / decoder_config 里。只看顶层会把 VLM MoE
    误判成 dense 模型，从而错误地走 `non_moe` 跳过 EP。
    """
    if not isinstance(config, dict):
        return None

    expert_fields = ("num_experts", "num_local_experts", "n_routed_experts", "num_experts_per_tok")
    nested_keys = (
        "text_config",
        "llm_config",
        "language_config",
        "decoder_config",
        "text_model_config",
        "language_model_config",
    )

    def _has_experts(cfg):
        for field in expert_fields:
            value = cfg.get(field)
            if isinstance(value, int) and value > 0:
                return True
        return False

    if _has_experts(config):
        return False

    for key in nested_keys:
        sub = config.get(key)
        if isinstance(sub, dict) and _has_experts(sub):
            return False

    return True


def flow_root():
    """flow 根目录：gates/ 的上一级。"""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def resolve_workdir(payload):
    """取本次运行的 workdir；相对路径按 flow 根解析（用例夹具用相对路径）。

    引擎里 state.workdir 是绝对值；用例（cases/*/case.json）里写成相对路径，
    这样同一份用例换机器也跑得动。
    """
    state = (payload or {}).get("state") or {}
    ctx = state.get("context") or {}
    workdir = ctx.get("workdir") or state.get("workdir") or "."
    if not os.path.isabs(workdir):
        workdir = os.path.join(flow_root(), workdir)
    return workdir


def _read_json(path):
    import json

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def probe_caps(payload, model_type, model_path):
    """探测 model_type 的适配能力：注册命中 / 是否专属 adapter / 已实现哪些接口。

    用例可以把结果固化到 `state.context.model_probe_fixture` 指向的 JSON：

        {"registered": true, "adapter_class": "Qwen3ModelAdapter",
         "adapter_module": "msmodelslim.model.qwen3.model_adapter",
         "default_fallback": false, "pipeline_interface": true,
         "smooth": true, "rotate": true}

    没有 fixture 时才真去 `PluginModelFactory().create()`。
    """
    state = (payload or {}).get("state") or {}
    ctx = state.get("context") or {}
    fixture = ctx.get("model_probe_fixture") or ""
    if fixture:
        path = fixture if os.path.isabs(fixture) else os.path.join(flow_root(), fixture)
        try:
            return _read_json(path)
        except Exception as e:
            raise RuntimeError("cannot read model_probe_fixture {}: {}".format(fixture, e))

    import importlib

    from msmodelslim.model import PluginModelFactory

    factory = PluginModelFactory()
    model_map = factory._get_model_map()
    adapter = factory.create(model_type, model_path)
    module = type(adapter).__module__ or ""
    caps = {
        "registered": model_type in model_map,
        "adapter_class": type(adapter).__name__,
        "adapter_module": module,
        "default_fallback": module.startswith("msmodelslim.model.default"),
        "pipeline_interface": False,
        "smooth": False,
        "rotate": False,
    }
    probes = (
        # msmodelslim 没有 model.interfaces；V0/V1 都由 interface_hub 导出
        (
            "pipeline_interface",
            "msmodelslim.model.interface_hub",
            ("ModelSlimPipelineInterfaceV0", "ModelSlimPipelineInterfaceV1"),
        ),
        (
            "smooth",
            "msmodelslim.model.interface_hub",
            (
                "FlexSmoothQuantInterface",
                "IterSmoothInterface",
                "SmoothQuantInterface",
                "KVSmoothFusedInterface",
                "OASQInterface",
            ),
        ),
        (
            "rotate",
            "msmodelslim.model.interface_hub",
            ("QuaRotInterface", "AdaptRotationInterface", "OnlineQuaRotInterface"),
        ),
    )
    for key, mod_name, names in probes:
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        for name in names:
            cls = getattr(mod, name, None)
            if cls is not None and isinstance(adapter, cls):
                caps[key] = True
                break
    return caps


def resolve_path(workdir, path):
    """相对路径解析：优先 workdir，退到 flow 根；绝对路径原样返回。

    生产里 agent 写的路径基本都是绝对路径；用例里写成相对路径，
    这样同一份 cases/ 换机器也能跑（workdir 相对、模型/练习配置相对 flow 根都支持）。
    """
    if not path:
        return path
    p = str(path)
    if os.path.isabs(p):
        return p
    in_workdir = os.path.join(workdir, p) if workdir else p
    if os.path.exists(in_workdir):
        return in_workdir
    in_flow = os.path.join(flow_root(), p)
    if os.path.exists(in_flow):
        return in_flow
    # 0.9 起 flow 根是包的 src/，用例夹具里的相对路径是按包根写的（tests/fixtures/...）
    in_pkg = os.path.join(os.path.dirname(flow_root()), p)
    if os.path.exists(in_pkg):
        return in_pkg
    return in_workdir
