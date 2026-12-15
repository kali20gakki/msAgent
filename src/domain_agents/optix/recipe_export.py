"""Shared delivery exports for OptiX (single-machine and PD).

Both exporters (``delivery.py`` and ``pd_delivery.py``) judge the winning
proposal against the brief objective and, when selected, write the candidate
recipe ``hyperparam-resolved.json`` next to the proposal. Tuner promotes that
file to ``state/hyperparam-resolved.json`` for FINAL_BENCH; the frozen
``baseline/resolved.json`` is never modified.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

DECISION_SCHEMA = "hyperparam-decision/v1"
DECISION_REL = "evidence/workflow/decision.json"
EFFECTIVE_RECIPE_NAME = "hyperparam-resolved.json"
_GENERATED_ARGS = frozenset({"host", "port", "served-model-name", "kv-transfer-config", "tensor-parallel-size"})
_PROTECTED_ENV = frozenset({"ASCEND_RT_VISIBLE_DEVICES", "NPU_VISIBLE_DEVICES"})


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _latency_ms(observed: dict[str, Any], axis: str) -> float | None:
    value = _number(observed.get(f"{axis}_ms"))
    if value is not None:
        return value
    seconds = _number(observed.get("time_to_first_token" if axis == "ttft" else "time_per_output_token"))
    return None if seconds is None else seconds * 1000.0


def build_selection_receipt(brief: dict[str, Any], proposal: dict[str, Any],
                            *, proposal_ref: str, proposal_sha256: str) -> dict[str, Any]:
    """Domain-side selection verdict against the brief objective (adopt or not)."""
    baseline_ref = brief.get("baseline_reference") or {}
    baseline = baseline_ref.get("metrics") or {}
    noise = _number(baseline_ref.get("noise_band_pct"))
    threshold = noise if noise is not None else 0.0
    constraints = ((brief.get("objective") or {}).get("constraints") or {})
    observed = ((proposal.get("internal_validation") or {}).get("observed") or {})

    base_tput = _number(baseline.get("throughput_qps"))
    cand_tput = _number(observed.get("generate_speed"))
    if cand_tput is None:
        cand_tput = _number(observed.get("throughput_qps"))
    if cand_tput is None:
        cand_tput = _number(observed.get("winner"))
    if base_tput is None:
        base_tput = _number(observed.get("baseline"))
    gain_pct = None if base_tput in (None, 0.0) or cand_tput is None else (cand_tput / base_tput - 1.0) * 100.0
    throughput_ok = gain_pct is not None and gain_pct > threshold

    latency: dict[str, Any] = {}
    axes_ok = True
    for axis in constraints.get("no_regression_axes") or []:
        if axis not in ("ttft", "tpot"):
            continue
        base = _number(baseline.get(f"{axis}_ms"))
        cand = _latency_ms(observed, axis)
        if base in (None, 0.0) or cand is None:
            axes_ok = False
            latency[axis] = {"baseline_ms": base, "candidate_ms": cand, "worse_pct": None}
        else:
            worse_pct = (cand - base) / base * 100.0
            axes_ok = axes_ok and worse_pct <= threshold
            latency[axis] = {"baseline_ms": base, "candidate_ms": cand, "worse_pct": round(worse_pct, 3)}
    slo = constraints.get("latency_slo") or {}
    slo_ok = True
    for axis in ("ttft", "tpot"):
        limit = _number(slo.get(axis))
        if limit is None:
            continue
        cand = _latency_ms(observed, axis)
        ok = cand is not None and cand <= limit
        slo_ok = slo_ok and ok
        latency.setdefault(axis, {})["slo_limit_ms"] = limit
        latency[axis]["slo_ok"] = ok
    golden_ok = True
    if constraints.get("golden_pass_required"):
        success_rate = _number(observed.get("success_rate"))
        golden_ok = success_rate is None or success_rate >= 1.0

    checks = {"throughput": throughput_ok, "no_regression": axes_ok, "latency_slo": slo_ok, "golden": golden_ok}
    selected = all(checks.values())
    return {
        "schema": DECISION_SCHEMA,
        "action": "stop",
        "directive": "adopt_best" if selected else "reject",
        "selected": selected,
        "proposal": proposal_ref,
        "proposal_sha256": proposal_sha256,
        "candidate_id": proposal.get("id"),
        "judge": {
            "metric": (brief.get("objective") or {}).get("maximize"),
            "baseline": base_tput,
            "value": cand_tput,
            "gain_pct": None if gain_pct is None else round(gain_pct, 4),
            "threshold_pct": threshold,
            "improved": throughput_ok,
        },
        "latency": latency,
        "checks": checks,
        "reason": "selected: positive throughput gain with no latency regression"
        if selected else "not selected: " + ", ".join(name for name, ok in checks.items() if not ok),
    }


def _coerce(value: Any) -> Any:
    if isinstance(value, (bool, int, float)):
        return value
    text = str(value)
    if text.lower() in ("true", "false"):
        return text.lower() == "true"
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            continue
    return text


def _baseline_resolved(brief: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    recipe_ref = Path(brief["baseline_reference"]["launch"]["recipe_ref"])
    resolved = json.loads(recipe_ref.read_text(encoding="utf-8"))
    if not isinstance(resolved, dict):
        raise ValueError("baseline recipe is not a JSON object")
    return recipe_ref, resolved


def build_effective_resolved(brief: dict[str, Any], proposal: dict[str, Any],
                             run_dir: Path) -> dict[str, Any]:
    """Single-machine candidate recipe = frozen baseline resolved + winning flags/env."""
    _recipe_ref, resolved = _baseline_resolved(brief)
    effective = copy.deepcopy(resolved)
    flags = (proposal.get("change") or {}).get("serving_flags")
    if not isinstance(flags, dict):
        raise ValueError("proposal has no serving_flags")
    command = json.loads((run_dir / "serve_command.json").read_text(encoding="utf-8"))
    argv = command.get("argv")
    if isinstance(argv, list) and argv:
        effective["serve_command"] = [str(arg) for arg in argv]
    if isinstance(effective.get("serve_args"), dict):
        serve_args = dict(effective["serve_args"])
        by_flag = {str(key).replace("_", "-"): key for key in serve_args}
        extra: list[str] = []
        for name, value in flags.items():
            if name in _GENERATED_ARGS:
                continue
            if name in by_flag:
                serve_args[by_flag[name]] = _coerce(value)
                continue
            if value is False or value is None:
                continue
            extra.append(f"--{name}")
            if value is not True:
                extra.append(str(value))
        effective["serve_args"] = serve_args
        effective["extra_serve_args"] = extra
    env = dict(effective.get("env") or {})
    for source in (command.get("env") or {}, (proposal.get("change") or {}).get("env") or {}):
        if isinstance(source, dict):
            for key, value in source.items():
                if isinstance(key, str) and isinstance(value, str) and key not in _PROTECTED_ENV:
                    env[key] = value
    effective["env"] = env
    overrides = {k: v for k, v in env.items() if k not in _PROTECTED_ENV}
    environment = effective.get("environment")
    if overrides and isinstance(environment, dict):
        profile = (environment.get("profiles") or {}).get("aisbench_env") or {}
        profile_env = profile.get("environment")
        if not isinstance(profile_env, dict):
            profile_env = profile["environment"] = {}
        profile_env.update(overrides)
    return effective


def build_pd_effective_resolved(brief: dict[str, Any], proposal: dict[str, Any],
                                workspace: Path) -> dict[str, Any]:
    """PD candidate recipe: baseline resolved with the verified winner plan applied.

    Reuses Tuner's proposal-to-recipe transform so the PD delta (archived
    scripts, env, ports) is validated by the same code as post-run verification.
    """
    from tuner.executors import post_run_target

    recipe_ref, resolved = _baseline_resolved(brief)
    root = recipe_ref.resolve().parent.parent
    refs = proposal.get("artifacts") or []
    summary_rel = next(ref for ref in refs if Path(ref).name == "pd_search_summary.json")
    pd_root = (workspace / summary_rel).resolve()
    best = json.loads((pd_root / "best_result.json").read_text(encoding="utf-8"))
    filename, index = best["source_ref"].split("#trials[")
    trial = json.loads((pd_root / filename).read_text(encoding="utf-8"))["trials"][int(index[:-1])]
    archive_id = trial["metadata"]["launch_plan"]["archive_id"]
    extras = [pd_root / "best_result.json", pd_root / filename, pd_root / "pd_search_summary.json",
              pd_root / "pd_deployments" / archive_id / "deployment.json"]
    pd_refs = [path.resolve().relative_to(root).as_posix() for path in extras]
    applied, _, _ = post_run_target.apply_proposal_to_resolved(
        resolved, brief, proposal, root, "/work/optix-pd",
        target={"pd": pd_refs}, lease_seconds=None)
    return applied


def write_decision(workspace: Path, receipt: dict[str, Any]) -> None:
    from tuner.state.artifacts import atomic_write_json

    path = workspace / DECISION_REL
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, receipt)


def write_effective(workspace: Path, effective: dict[str, Any] | None) -> None:
    from tuner.state.artifacts import atomic_write_json

    path = workspace / EFFECTIVE_RECIPE_NAME
    if effective is not None:
        atomic_write_json(path, effective)
    else:
        path.unlink(missing_ok=True)
