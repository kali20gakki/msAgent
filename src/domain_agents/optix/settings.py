"""Read Hyperparam settings, latency references and PD connector identity."""

import json
import math
from pathlib import Path


def optix_settings(brief):
    recipe_path = Path(brief["baseline_reference"]["launch"]["recipe_ref"]).resolve()
    allowed = {Path(path).resolve() for path in brief["process"]["read_only_paths"]}
    if recipe_path not in allowed:
        raise ValueError("baseline recipe is not authorized for reading")
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    options = recipe.get("optix", {})
    if not isinstance(options, dict):
        raise ValueError("frozen optix settings must be an object")
    settings = {"search_trials": None, "allow_concurrency_search": False, "forbidden_changes": [],
                "metrics_enabled": False, "metrics_interval_seconds": 1.0, **options}
    if type(settings["metrics_enabled"]) is not bool:
        raise ValueError("optix.metrics_enabled must be a boolean")
    interval = settings["metrics_interval_seconds"]
    if type(interval) not in (int, float) or not math.isfinite(interval) or interval <= 0:
        raise ValueError("optix.metrics_interval_seconds must be a finite positive number")
    return settings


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
    缺该轴（毫秒），agent 依 SKILL.md 的优先级规则取用，两轴全缺才按域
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


def baseline_connector(deployment):
    """Read the transport from both frozen services instead of template defaults."""
    connectors = []
    for service in deployment["services"]:
        if service["role"] not in {"prefill", "decode"}:
            continue
        argv = service["argv"]
        raw = next((arg.split("=", 1)[1] for arg in argv if arg.startswith("--kv-transfer-config=")), None)
        if raw is None and "--kv-transfer-config" in argv:
            index = argv.index("--kv-transfer-config")
            if index + 1 < len(argv):
                raw = argv[index + 1]
        if raw is None:
            raise ValueError("frozen PD service lacks KV transfer configuration")
        try:
            config = json.loads(raw)
        except json.JSONDecodeError:
            # Legacy resolved recipes preserve shell-escaped JSON quotes.
            config = json.loads(raw.replace('\\"', '"'))
        connector = config.get("kv_connector") if isinstance(config, dict) else None
        if not isinstance(connector, str) or not connector:
            raise ValueError("frozen PD service lacks a KV connector")
        connectors.append(connector)
    if not connectors or len(set(connectors)) != 1:
        raise ValueError("frozen P/D services must use the same KV connector")
    return connectors[0]
