#!/usr/bin/env python3
"""EVALUATE 门禁：评测结果有效（加载成功、逐数据集有分数/证据、history 已写）。

mode=success（默认）：有效才过；
mode=invalid：无效才过（用于"重来一次"的边，次数由边的 max_takes 管）。
gate-test 无 run_id 时只判 status / eval_valid。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from biz import goal as _goal, eval_structure_errors  # noqa: E402


def emit(passed: bool, reason: str) -> int:
    print(json.dumps({"pass": passed, "reason": reason,
                      "verdict": {"gate_pass": passed}}, ensure_ascii=False))
    return 0


def latest_round(work: Path) -> int:
    best = 0
    for p in work.glob("round_*"):
        if p.is_dir() and p.name.split("_")[1].isdigit():
            best = max(best, int(p.name.split("_")[1]))
    return best or 1


def errors_of(payload: dict, obs: dict) -> list[str]:
    state = payload.get("state") or {}
    raw_work = (state.get("context") or {}).get("workdir")
    if not raw_work:
        return ["workdir missing"]
    work = Path(raw_work).resolve()
    rnd = int(obs.get("round") or latest_round(work))
    p = work / f"round_{rnd}/eval_result.json"
    if not p.is_file():
        return [f"round_{rnd}/eval_result.json 缺失"]
    try:
        data = json.loads(p.read_text(encoding="utf-8-sig"))
    except Exception:  # noqa: BLE001
        return ["eval_result 不是合法 JSON"]
    errs: list[str] = []
    if not (data.get("runtime_load") or {}).get("ok"):
        errs.append("runtime_load.ok 不为 true")
    datasets = data.get("datasets") or {}
    if not datasets:
        errs.append("datasets 为空")
    structure = eval_structure_errors(_goal(payload), data)
    errs.extend(structure)
    for name in ("history/history.yaml", "history/accuracy.yaml"):
        if not (work / name).is_file():
            errs.append(f"{name} 缺失（先跑 record_round.py）")
    return errs


def main() -> int:
    payload = json.load(sys.stdin)
    gate = payload.get("gate") or {}
    obs = payload.get("observation") or {}
    mode = gate.get("mode", "success")

    if not payload.get("run_id"):
        ok = bool(obs.get("eval_valid"))
        passed = (not ok) if mode == "invalid" else ok
        return emit(passed, f"eval_valid={obs.get('eval_valid')!r}")

    errs = errors_of(payload, obs)
    if mode == "invalid":
        return emit(bool(errs), "；".join(errs) if errs else "eval ok（不需要重来）")
    if errs:
        return emit(False, "；".join(errs))
    return emit(True, f"eval valid; round={obs.get('round')}")


if __name__ == "__main__":
    raise SystemExit(main())
