"""Read Kernel options from the frozen launch recipe, without changing the brief."""

from __future__ import annotations

import copy
import os
from pathlib import Path

from .context import contained, digest
from .contracts import ContractError, finite_number, read_json


def load_config(context):
    ref = context.brief["baseline_reference"]["launch"]["recipe_ref"]
    path = Path(ref)
    path = path.resolve() if path.is_absolute() else contained(context.run_root, path)
    if not any(path == root or path.is_relative_to(root) for root in context.read_only):
        raise ContractError("Kernel recipe must be covered by read_only_paths")
    resolved = read_json(path)
    if "tuning" in resolved:
        raise ContractError("legacy tuning is removed; migrate to kernel using the setup tool")
    section = "kernel" if "kernel" in resolved else None
    raw = resolved.get("kernel", {})
    if not isinstance(raw, dict):
        raise ContractError("kernel must be an object")
    options = {"max_rounds": None,
               "no_gain_rounds": None, "no_gain_pct": 0,
               "cann_auto_clone": False}
    options.update(raw)
    # judge→goal 管道已拆：旧配置残留的 goal_throughput_pct 不再进入有效配置，
    # 也不得让 Agent 误以为存在达标即停目标。
    options.pop("goal_throughput_pct", None)
    knowledge = resolved.get("knowledge", {})
    if isinstance(knowledge, dict):
        default = os.environ.get("MSAGENT_KNOWLEDGE_ROOT") or str(Path(os.environ.get("USER_DATA_PATH", "~/.cache/msagent")) / "knowledge")
        knowledge = {"enabled": True, "root": default, **knowledge}
        knowledge["root"] = str(Path(knowledge["root"]).expanduser()) if isinstance(knowledge["root"], str) else knowledge["root"]
    options["knowledge"] = knowledge
    if (context.brief["process"].get("round_budget") is not None
            and not context.brief["process"].get("budget_control")
            and options["max_rounds"] is not None):
        raise ContractError("round_budget conflicts with kernel.max_rounds")
    for key in ("max_rounds", "no_gain_rounds"):
        value = options[key]
        if value is not None and (type(value) is not int or value < 1):
            raise ContractError(f"kernel.{key} must be a positive integer or null")
    for key in ("no_gain_pct",):
        value = options[key]
        if value is not None:
            finite_number(value, f"kernel.{key}")
            if value < 0:
                raise ContractError(f"kernel.{key} must be nonnegative")
        elif key == "no_gain_pct":
            raise ContractError("kernel.no_gain_pct cannot be null")
    if type(options["cann_auto_clone"]) is not bool:
        raise ContractError("kernel.cann_auto_clone must be boolean")
    brief = copy.deepcopy(context.brief)
    # judge→goal 管道已拆（12-16）：judge 只是测量协议里每轮 keep/rollback
    # 的量尺，不再折算成 kernel 的目标值——算子优化层的停止理由收敛为
    # max_rounds/time_exhausted/candidates_exhausted/no_gain，不存在
    # 「达标即停」。
    return {"options": options, "section": section, "recipe_ref": str(path),
            "recipe_sha256": digest(resolved), "brief": brief}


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
