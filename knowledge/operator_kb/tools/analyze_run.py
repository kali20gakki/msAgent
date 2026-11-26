"""Summarize one tuning run's knowledge-base usage and flag problems.

Usage: python3 analyze_run.py <run_dir> [--audit <adapter-audit/experience.jsonl>]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def load_events(run: Path) -> list[dict]:
    path = run / "events" / "events.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def audit_rows(path: Path, run: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [row for row in rows if Path(str(row.get("request_path", ""))).resolve().is_relative_to(run.resolve())]


def main() -> int:
    run = Path(sys.argv[1]).resolve()
    audit = Path(sys.argv[2]) if len(sys.argv) > 2 else run.parents[1] / "adapter-audit" / "experience.jsonl"
    events = load_events(run)
    rows = audit_rows(audit, run)

    print(f"run: {run.name}  events: {len(events)}  kb_ops: {len(rows)}")
    phases = {}
    for event in events:
        phase = event.get("phase") or "?"
        phases[phase] = phases.get(phase, 0) + 1
    print("phases:", ", ".join(f"{k}={v}" for k, v in phases.items()))

    stop = [e for e in events if e["type"] in {"run_stopped", "run_retired"}]
    for event in stop:
        payload = event.get("payload", {})
        print(f"stop: {payload.get('reason')} | {str(payload.get('detail'))[:100]}")

    kernel = list((run / "kernel").glob("*/kernel_result.json"))
    if kernel:
        data = json.loads(kernel[0].read_text())
        print("kernel_result:", data.get("status"), "proposals:", len(data.get("proposals") or []))
    else:
        print("kernel_result: missing")

    for row in rows:
        result = row.get("result", {})
        detail = {
            "status": result.get("status"),
            "candidates": len(result.get("candidates") or []),
            "analogous": len(result.get("analogous") or []),
            "methods": len(result.get("methods") or []),
            "candidate_id": (result.get("candidate_id") or "")[:12],
            "measurement_id": result.get("measurement_id"),
        }
        print(f"  {row.get('operation'):8} {detail}")

    knowledge_dir = run / "kernel" / "c0-r1" / "evidence" / "knowledge"
    if knowledge_dir.is_dir():
        print("evidence files:", ", ".join(sorted(p.name for p in knowledge_dir.iterdir())))
    else:
        print("evidence files: none")

    problems = []
    if not rows:
        problems.append("agent never called the knowledge adapter")
    if rows and not any(r.get("operation") == "record" for r in rows):
        problems.append("no record written: the attempt is not visible to later runs")
    if any(r.get("operation") == "publish" and r.get("result", {}).get("status") not in {"created", "unchanged"} for r in rows):
        problems.append("publish rejected")
    if not kernel:
        problems.append("no kernel_result.json")
    print("problems:", problems or "none")
    return 0


if __name__ == "__main__":
    sys.exit(main())
