"""Collect frozen Tuner inputs for preparing an OptiX Agent PD experiment."""

from __future__ import annotations

import json
import copy
import os
import subprocess
from pathlib import Path

from domain_agents.optix.pd_baseline import load_pd_baseline
from domain_agents.optix.benchmark_spec import install_named_configs
from domain_agents.optix.pd_resources import assign_pd_rpc_ports, pd_nodes_from_plan


def optix_settings(brief):
    recipe_path = Path(brief["baseline_reference"]["launch"]["recipe_ref"]).resolve()
    allowed = {Path(path).resolve() for path in brief["process"]["read_only_paths"]}
    if recipe_path not in allowed:
        raise ValueError("baseline recipe is not authorized for reading")
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    options = recipe.get("optix", {})
    if not isinstance(options, dict):
        raise ValueError("frozen optix settings must be an object")
    return {"search_trials": None, "allow_concurrency_search": False, "forbidden_changes": [], **options}


def check_optix_environment():
    """Ensure the selected OptiX interpreter registers the real PD plugin."""
    python = os.environ.get("OPTIX_PYTHON")
    if not python:
        raise ValueError("OPTIX_PYTHON is required for native PD execution")
    code = (
        "import importlib.metadata as m, importlib.util as u, pathlib, sys; "
        "eps=m.entry_points(); "
        "eps=eps.select(group='optix.plugins') if hasattr(eps,'select') else eps.get('optix.plugins',()); "
        "ok=any(e.name=='vllm_pd_simulator' for e in eps); "
        "spec=u.find_spec('vllm_pd_simulator'); "
        "ok=ok and spec and u.find_spec('fabric'); "
        "sys.exit(2) if not ok else None; "
        "root=pathlib.Path(spec.origin).parent/'scripts'/'pd'; "
        "names=('run_pd_prefill.sh','run_pd_decode.sh','run_pd_proxy.sh',"
        "'check_pd_process.sh','stop_pd_process.sh',"
        "'load_balance_proxy_server_example.py','load_balance_proxy_layerwise_server_example.py'); "
        "missing=[name for name in names if not (root/name).is_file()]; "
        "print('Missing PD scripts in '+str(root)+': '+', '.join(missing)) if missing else None; "
        "sys.exit(3 if missing else 0)"
    )
    try:
        result = subprocess.run([python, "-c", code], capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("cannot check OptiX PD plugin environment") from exc
    if result.returncode == 3:
        raise ValueError("OPTIX_PYTHON PD plugin is missing required runtime scripts: " + result.stdout.strip())
    if result.returncode:
        raise ValueError("OPTIX_PYTHON requires the installed vllm_pd_simulator plugin and fabric dependency")


def check_slo_feasibility(brief):
    """Warn when a declared latency SLO is below the frozen baseline measurement.

    声明轴的上限低于冻结基线同轴实测是合法目标（用户可以要求优化到比基线
    更严的水准），不拦截发车；但基线是参照物，其复测在当前复测合规门下
    无法满足该上限，任务会在搜索烧完后在交付前的验证阶段失败。这里把该
    后果在发车时说清，裁决权在用户：确认目标就带着风险继续，或放宽上限。
    基线延迟缺席时不提示。SLO 未声明时无事可查。
    """
    constraints = ((brief.get("objective") or {}).get("constraints") or {}).get("latency_slo") or {}
    for axis, limit in constraints.items():
        measured = (brief["baseline_reference"].get("metrics") or {}).get(f"{axis}_ms")
        if not isinstance(measured, (int, float)) or isinstance(measured, bool):
            continue
        if measured > limit:
            print(
                f"WARNING: declared {axis} SLO {limit:g}ms is below the frozen baseline "
                f"measurement {measured:g}ms. This is a valid optimization target, but the "
                f"baseline-side verification cannot satisfy it, so the run will likely fail "
                f"at delivery verification after the search completes. Confirm this is the "
                f"intended target or relax the limit before relying on the result.",
                flush=True,
            )


def _valid_ms(value):
    """毫秒读数合法性：非布尔正数。0/负/类型错都不要。"""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0


def latency_slo_source(brief):
    """Resolve the latency reference per axis; every axis resolves to a value.

    OptiX 的完整性检查要求 TPOT SLO 必填（optix 侧问题单问题 3），"未声明"
    必须有替代来源，**不允许空值**。每轴的来源优先级：

    1. brief 约束声明（用户显式给的，毫秒）——最高优先级；
    2. 链上前一槽位交付实测（brief ``process.prior_state`` 指针文件的
       ``claimed_summary.claimed_latency`` 候选侧读数，kernel 等实测延迟
       的槽位才有）——"链上前一域优化后已做到的水准"；
    3. 冻结基线同轴实测（brief ``baseline_reference.metrics``，发车前脊柱
       实测的底座延迟）——上一槽位没测延迟时的兜底，语义是"起码别比
       原始底座差"。

    指针文件只认 read_only 白名单内的路径；来源缺数不算错——返回表里
    缺该轴（毫秒），agent 依 agent.md 的优先级规则取用，两轴全缺才按域
    契约报 needs_input。
    """
    source: dict[str, float] = {}
    declared = ((brief.get("objective") or {}).get("constraints") or {}).get("latency_slo") or {}
    for axis in ("ttft", "tpot"):
        limit = declared.get(axis)
        if _valid_ms(limit):
            source[axis] = float(limit)
    if len(source) == 2:
        return source
    prior = _prior_slot_latency(brief)
    for axis, value in (prior or {}).items():
        if axis not in source:
            source[axis] = value
    if len(source) == 2:
        return source
    metrics = brief.get("baseline_reference", {}).get("metrics") or {}
    for axis in ("ttft", "tpot"):
        if axis not in source:
            measured = metrics.get(f"{axis}_ms")
            if _valid_ms(measured):
                source[axis] = float(measured)
    return source


def _prior_slot_latency(brief):
    """Read the previous slot's delivered latency from its result file.

    brief ``process.prior_state`` 是链上前一槽位 result.json 的指针（脊柱
    装配、随行进 read_only 白名单）。kernel 等会实测延迟的槽位在该文件的
    ``claimed_summary.claimed_latency`` 带候选侧两轴绝对读数。文件缺席、
    无该键或读数类型不对都返回 None：探不出不算数，不猜数。
    """
    pointer = brief.get("process", {}).get("prior_state")
    if not isinstance(pointer, str) or not pointer.strip():
        return None
    allowed = {Path(path).resolve() for path in brief["process"].get("read_only_paths") or []}
    path = Path(pointer).resolve()
    if path not in allowed or not path.is_file():
        return None
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    claimed = result.get("claimed_summary")
    latency = claimed.get("claimed_latency") if isinstance(claimed, dict) else None
    if not isinstance(latency, dict):
        return None
    axes = {}
    for axis, key in (("ttft", "ttft_ms"), ("tpot", "tpot_ms")):
        value = latency.get(key)
        if _valid_ms(value):
            axes[axis] = float(value)
    return axes or None


def prepare_inputs(brief):
    """Provide explicit inputs without treating them as a runnable PD config."""
    check_slo_feasibility(brief)
    check_optix_environment()
    deployment = load_pd_baseline(brief)
    nodes = assign_pd_rpc_ports(pd_nodes_from_plan(deployment, brief["resource_grant"]), brief["resource_grant"])
    benchmark = prepare_benchmark(brief)
    protocol = brief["measurement_protocol"]["bench_protocol"]
    spec = json.loads(Path(protocol["spec_file"]["path"]).read_text(encoding="utf-8"))
    return {
        "mode": "optix_agent_pd_inputs",
        "deployment": deployment,
        "nodes": nodes,
        "benchmark": benchmark,
        "benchmark_perf": spec["perf"],
        "constraints": brief["objective"]["constraints"],
        # 上一槽位交付的延迟实测（kernel 等会测延迟的域才有）：用户未声明
        # SLO 时这是 OptiX 必填 TPOT SLO 的合法来源——链上前一槽位优化后的
        # 实测值，即"在当前底座上已经做到的水准"。声明了 SLO 的轴以声明为
        # 准（check_slo_feasibility 已按声明面核对），本字段只补未声明轴。
        "prior_delivered_latency": latency_slo_source(brief),
        "optix": optix_settings(brief),
        "resource_grant": brief["resource_grant"],
        "workspace": brief["process"]["workspace_dir"],
        "tuner_pythonpath": str(Path(__file__).resolve().parents[2]),
    }


def prepare_benchmark(brief):
    """Write named AISBench configs in this workspace using the frozen spec."""
    plan = load_pd_baseline(brief)
    workspace = Path(brief["process"]["workspace_dir"]).resolve()
    allowed = {Path(path).resolve() for path in brief["process"]["read_only_paths"]}
    protocol = brief["measurement_protocol"]["bench_protocol"]
    spec_path = Path(protocol["spec_file"]["path"]).resolve()
    if spec_path not in allowed:
        raise ValueError("benchmark specification is not authorized for reading")
    raw = spec_path.read_bytes()
    recipe = json.loads(Path(brief["baseline_reference"]["launch"]["recipe_ref"]).read_text(encoding="utf-8"))
    tokenizer = (recipe.get("aisbench_args") or {}).get("model_path")
    if not isinstance(tokenizer, str) or not Path(tokenizer, "tokenizer_config.json").is_file():
        raise ValueError("controller-readable benchmark tokenizer is required")
    proxy = plan["endpoint"]
    mapped = copy.deepcopy(brief)
    mapped["identity"]["model"]["path"] = tokenizer
    mapped["baseline_reference"]["effective_config"]["serving_flags"].update(
        {"host": proxy["host"], "port": proxy["port"], "served-model-name": proxy["model"]}
    )
    root = workspace / "optix-pd-aisbench"
    if not root.resolve().is_relative_to(workspace):
        raise ValueError("benchmark configuration escapes workspace")
    for kind in ("models", "datasets"):
        (root / kind).mkdir(parents=True, exist_ok=True)
    return install_named_configs(mapped, raw, root, allow_concurrency=optix_settings(brief)["allow_concurrency_search"])
