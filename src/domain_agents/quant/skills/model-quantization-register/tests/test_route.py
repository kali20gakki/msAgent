#!/usr/bin/env python3
"""Contract test for routing/route.py.

Run: python tests/test_route.py
Not part of agfsm gate-test (that covers gates only).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "src"
ROUTE = ROOT / "routing" / "route.py"
GRAPH = ROOT / "graph.json"

EXPECTED = {
    "GOAL": ["goal_abort", "goal_ok", "goal_retry"],
    "ENV_QUANT": ["env_fatal", "env_disk_low", "env_retry", "env_fail", "env_ok_fp_eval", "env_ok_strategy"],
    "FP_EVAL": ["fp_eval_fail", "fp_eval_retry", "fp_eval_ok"],
    

    "ADAPT": ["adapt_fail", "adapt_ok"],
    "QUANTIZE": ["quant_fatal", "quant_env_fail", "quant_scheme_fail", "quant_model_fail", "quant_retry", "quant_fail", "quant_ok"],
    "EVALUATE": ["eval_fail", "eval_retry", "eval_done"],
    "SUMMARY": ["summary_pass", "summary_retry", "summary_fail"],
}


def call(payload: dict) -> dict:
    out = subprocess.run([sys.executable, str(ROUTE)], input=json.dumps(payload),
                         capture_output=True, text=True, encoding="utf-8")
    return json.loads((out.stdout or "").strip().splitlines()[-1])


def main() -> int:
    graph = json.loads(GRAPH.read_text(encoding="utf-8"))
    failed = []
    for state, order in EXPECTED.items():
        edges = [e["id"] for e in graph["states"][state]["edges"]]
        payload = {"state": {"state": state}, "admissible": [{"edge": e} for e in edges]}
        got = call(payload)["edge"]
        want = next(e for e in order if e in edges)
        if got != want:
            failed.append((state, got, want))
        print(f"{state}: {got}")

    strategy_cases = [
        ({'continue_tuning': True}, ['strategy_next', 'strategy_summary'], 'strategy_next'),
        ({'continue_tuning': False}, ['strategy_next', 'strategy_summary'], 'strategy_summary'),
        ({'continue_tuning': False}, ['strategy_next'], 'strategy_next'),
    ]
    for obs, edges, want in strategy_cases:
        payload = {'state': {'state': 'STRATEGY'}, 'observation': obs,
                   'admissible': [{'edge': e} for e in edges]}
        got = call(payload).get('edge')
        if got != want:
            failed.append(('STRATEGY', got, want))
        print(f'STRATEGY {obs}: {got}')

    escalations = [
        ({"resume_to": "ENV_QUANT"}, ["resume_env", "escalate_retry", "escalate_abort"], "escalate_retry"),
        ({"resume_to": "ENV_QUANT"}, ["resume_env", "escalate_abort"], "escalate_abort"),
        ({"resume_to": "ENV_QUANT"}, ["resume_env"], "resume_env"),
    ]
    for obs, edges, want in escalations:
        payload = {"state": {"state": "ESCALATE"}, "observation": obs,
                   "admissible": [{"edge": e} for e in edges]}
        got = call(payload)["edge"]
        if got != want:
            failed.append(("ESCALATE", got, want))
        print(f"ESCALATE {edges}: {got}")

    if failed:
        print("FAILED:", failed)
        return 1
    print("routing contract: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
