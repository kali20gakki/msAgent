"""Read Kernel options from the frozen launch recipe, without changing the brief."""

from __future__ import annotations

import copy
from pathlib import Path

from .context import contained, digest
from .contracts import ContractError, finite_number, read_json

DEFAULT_ACCURACY_MAX_DROP_PP = 3.0
# 整网精度读数中允许的截断样本占比上限（百分比）：超限的锚拒收、超限的候选按精度失败。
DEFAULT_ACCURACY_MAX_TRUNCATED_PCT = 5.0


def load_config(context):
    ref = context.brief["baseline_reference"]["launch"]["recipe_ref"]
    path = Path(ref)
    path = path.resolve() if path.is_absolute() else contained(context.run_root, path)
    if not any(path == root or path.is_relative_to(root) for root in context.read_only):
        raise ContractError("Kernel recipe must be covered by read_only_paths")
    resolved = read_json(path)
    if "kernel" in resolved and "tuning" in resolved:
        raise ContractError("use kernel only; kernel and legacy tuning cannot coexist")
    section = "kernel" if "kernel" in resolved else "tuning" if "tuning" in resolved else None
    raw = resolved.get(section, {}) if section else {}
    if not isinstance(raw, dict):
        raise ContractError("kernel must be an object")
    options = {"goal_throughput_pct": None, "max_rounds": None,
               "no_gain_rounds": None, "no_gain_pct": context.brief["baseline_reference"]["noise_band_pct"],
               # 整网精度门（GPQA-Diamond 全量 198 题，1 题≈0.5pp、复测波动约 ±3pp）：
               # 候选准确率相对 D 段自测锚允许下降的百分点上限。
               "accuracy_max_drop_pp": DEFAULT_ACCURACY_MAX_DROP_PP,
               "accuracy_max_truncated_pct": DEFAULT_ACCURACY_MAX_TRUNCATED_PCT,
               "cann_auto_clone": False}
    options.update(raw)
    if context.brief["process"].get("round_budget") is not None and not context.brief["process"].get("budget_control") and any(
            options[k] is not None for k in ("max_rounds", "no_gain_rounds")):
        raise ContractError("round_budget conflicts with kernel.max_rounds/no_gain_rounds")
    for key in ("max_rounds", "no_gain_rounds"):
        value = options[key]
        if value is not None and (type(value) is not int or value < 1):
            raise ContractError(f"kernel.{key} must be a positive integer or null")
    for key in ("goal_throughput_pct", "no_gain_pct", "accuracy_max_drop_pp", "accuracy_max_truncated_pct"):
        value = options[key]
        if value is not None:
            finite_number(value, f"kernel.{key}")
            if value < 0 or (key == "goal_throughput_pct" and value == 0):
                raise ContractError(f"kernel.{key} must be {'positive' if key.startswith('goal') else 'nonnegative'}")
        elif key != "goal_throughput_pct":
            raise ContractError(f"kernel.{key} cannot be null")
    if options["accuracy_max_truncated_pct"] > 100:
        raise ContractError("kernel.accuracy_max_truncated_pct must be a 0-100 percentage")
    if type(options["cann_auto_clone"]) is not bool:
        raise ContractError("kernel.cann_auto_clone must be boolean")
    brief = copy.deepcopy(context.brief)
    goal = options["goal_throughput_pct"]
    goal_source = "brief.measurement_protocol.judge"
    if goal is not None:
        baseline = finite_number(brief["baseline_reference"]["metrics"].get("throughput_qps"),
                                 "throughput baseline", positive=True)
        judge = {"metric": "throughput_qps", "op": ">=", "value": baseline * (1 + goal / 100)}
        brief["measurement_protocol"]["judge"] = judge
        goal_source = f"resolved.{section}.goal_throughput_pct"
    return {"options": options, "section": section, "recipe_ref": str(path),
            "recipe_sha256": digest(resolved), "goal_source": goal_source,
            "judge": brief["measurement_protocol"]["judge"], "brief": brief}


def check_cann_source(context, repo, branch):
    from .contracts import atomic_json
    config = load_config(context)
    if not config["options"]["cann_auto_clone"]:
        raise ContractError("kernel.cann_auto_clone=false: automatic CANN source download is not authorized")
    if repo not in {"ops-nn", "ops-transformer", "ops-math", "ops-cv"}:
        raise ContractError("unsupported CANN repository")
    version = context.brief["identity"]["framework"]["versions"]["cann"]
    if branch != version:
        raise ContractError("automatic CANN clone requires the exact frozen CANN version; otherwise needs_input")
    receipt = {"authorized": True, "repo": repo, "branch": branch,
               "url": f"https://gitcode.com/cann/{repo}.git", "config_sha256": digest(config)}
    atomic_json(context.writable(context.evidence / "workflow" / "cann-source-authorization.json"), receipt)
    return receipt
