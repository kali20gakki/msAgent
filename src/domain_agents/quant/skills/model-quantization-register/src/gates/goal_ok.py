#!/usr/bin/env python3
"""GOAL 门禁：逐字段验 observation（目标事实的唯一来源）。

两种用法：
  mode=success（默认）：字段全对才过；
  mode=invalid：字段有错才过（用于"重来一次"的边，次数由边的 max_takes 管）。
gate-test 无 run_id 时只判 status。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def emit(passed: bool, reason: str) -> int:
    print(json.dumps({"pass": passed, "reason": reason,
                      "verdict": {"gate_pass": passed}}, ensure_ascii=False))
    return 0


def errors_of(payload: dict, obs: dict) -> list[str]:
    state = payload.get("state") or {}
    ctx = state.get("context") or {}
    raw_work = ctx.get("workdir")
    if not raw_work:
        return ["workdir missing"]
    work = Path(raw_work).resolve()
    goal = obs
    errs: list[str] = []

    required = ["model_path", "model_type", "save_path", "device_type", "accuracy_requirement"]
    missing = [k for k in required if not goal.get(k)]
    if missing:
        errs.append(f"goal missing: {missing}")
    if goal.get("device_type") not in {"npu", "cpu"}:
        errs.append(f"device_type invalid: {goal.get('device_type')!r}")
    if goal.get("model_path") and not Path(str(goal["model_path"])).exists():
        errs.append("model_path missing")
    if goal.get("save_path"):
        save = Path(str(goal["save_path"]))
        save_abs = save if save.is_absolute() else (work / save)
        try:
            save_abs.resolve().relative_to(work)
        except ValueError:
            errs.append("save_path 必须在 workdir 下（例如 round_1/quantized）")
    if goal.get("device_type") == "npu" and not goal.get("device_indices"):
        errs.append("npu device_indices missing")
    if "eval_datasets" in goal:
        errs.append("不要用 eval_datasets；per_dataset 的 key 就是数据集清单")

    req = goal.get("accuracy_requirement")
    if not isinstance(req, dict):
        errs.append("accuracy_requirement invalid")
        return errs
    for stale in ("mode", "target"):
        if stale in req:
            errs.append(f"accuracy_requirement 不该再有 {stale}（只按数据集给 max_loss）")
    per = req.get("per_dataset")
    if not isinstance(per, dict) or not per:
        errs.append("accuracy_requirement.per_dataset 不能为空")
        return errs
    for name, ov in per.items():
        if not isinstance(ov, dict) or ov.get("max_loss") is None:
            errs.append(f"per_dataset[{name}] 缺 max_loss")
            continue
        try:
            if float(ov["max_loss"]) <= 0:
                errs.append(f"per_dataset[{name}].max_loss 必须 > 0")
        except (TypeError, ValueError):
            errs.append(f"per_dataset[{name}].max_loss 数值无效")
        if isinstance(ov, dict) and "target" in ov:
            errs.append(f"per_dataset[{name}].target 已废弃（只保留 max_loss）")
    return errs


def main() -> int:
    payload = json.load(sys.stdin)
    gate = payload.get("gate") or {}
    obs = payload.get("observation") or {}
    mode = gate.get("mode", "success")

    if not payload.get("run_id"):
        ok = obs.get("status") == "ok" and not obs.get("state_failure")
        passed = (not ok) if mode == "invalid" else ok
        return emit(passed, f"status={obs.get('status')!r}")

    if mode == "invalid":
        errs = errors_of(payload, obs)
        return emit(bool(errs), "；".join(errs) if errs else "goal ok（不需要重来）")

    if obs.get("status") != "ok" or obs.get("state_failure"):
        return emit(False, f"observation not ok: {obs.get('status')!r}")
    errs = errors_of(payload, obs)
    if errs:
        return emit(False, "；".join(errs))
    return emit(True, "goal ok")


if __name__ == "__main__":
    raise SystemExit(main())
