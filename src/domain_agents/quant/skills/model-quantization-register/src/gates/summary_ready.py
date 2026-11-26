#!/usr/bin/env python3
"""STRATEGY -> SUMMARY 的门：最新一轮评测全部达标才放行。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from biz import goal as _goal, eval_errors, eval_data  # noqa: E402


def emit(passed: bool, reason: str) -> int:
    print(json.dumps({"pass": passed, "reason": reason,
                      "verdict": {"gate_pass": passed}}, ensure_ascii=False))
    return 0


def latest_eval(work: Path) -> tuple[dict | None, dict | None]:
    rounds = sorted([p for p in work.glob("round_*") if p.is_dir()],
                    key=lambda p: int(p.name.split("_")[1]) if p.name.split("_")[1].isdigit() else 0)
    for rd in reversed(rounds):
        p = rd / "eval_result.json"
        if p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8-sig"))
            except Exception:  # noqa: BLE001
                return None, None
            fp = work / "fp_baseline.json"
            try:
                fp_data = json.loads(fp.read_text(encoding="utf-8-sig")) if fp.is_file() else None
            except Exception:  # noqa: BLE001
                fp_data = None
            return data, fp_data
    return None, None


def main() -> int:
    payload = json.load(sys.stdin)
    obs = payload.get("observation") or {}
    if not payload.get("run_id"):
        return emit(bool(obs.get("summary_ready")), f"summary_ready={obs.get('summary_ready')!r}")
    state = payload.get("state") or {}
    raw_work = (state.get("context") or {}).get("workdir")
    if not raw_work:
        return emit(False, "workdir missing")
    ctx = state.get("context") or {}
    data, _rnd = eval_data(payload)
    if data is None:
        data, fp_data = latest_eval(Path(raw_work).resolve())
    else:
        fp_data = None
    if not data:
        return emit(False, "没有 eval_result，先评测")
    errors = eval_errors(_goal(payload), data, require_satisfied=True,
                          fp_data=fp_data, ctx=ctx)
    if errors:
        return emit(False, "; ".join(errors))
    return emit(True, "全部目标数据集达标")


if __name__ == "__main__":
    raise SystemExit(main())
