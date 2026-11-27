"""Rolling functional health check for one tuning run's knowledge-base usage.

Validates every adapter operation's request/result structure while the run is
still going, instead of waiting for the final report.

Usage: python3 health_check.py <run_dir> [interval_seconds] [max_minutes]
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

AUDIT_NAME = Path("adapter-audit") / "experience.jsonl"
VERDICTS = {"kept", "restored", "operator_only", "no_gain", "unknown"}
OUTCOMES = {"passed", "compile_failure", "precision_failure", "no_gain", "infrastructure_failure"}
SEARCH_KEYS = ("candidates", "analogous", "methods")


def load_audit(run: Path) -> list[dict]:
    audit = run.parents[1] / AUDIT_NAME
    if not audit.is_file():
        return []
    rows = []
    for line in audit.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if Path(str(row.get("request_path", ""))).resolve().is_relative_to(run.resolve()):
            rows.append(row)
    return rows


def check_operation(row: dict) -> list[str]:
    problems = []
    operation = row.get("operation")
    request_path = Path(str(row.get("request_path", "")))
    result = row.get("result") or {}

    if not request_path.is_file():
        problems.append(f"{operation}: request file missing")
        return problems
    try:
        request = json.loads(request_path.read_text(encoding="utf-8"))
    except ValueError as exc:
        return [f"{operation}: request is not valid JSON ({exc})"]

    context = request.get("context")
    if operation == "get_method" or (operation == "search" and context is None):
        return problems
    if not isinstance(context, dict) or not {"domain", "identity"}.issubset(context):
        problems.append(f"{operation}: context missing domain/identity")
    else:
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
            from operators import Context

            Context.parse(context)
        except Exception as exc:  # noqa: BLE001 - any parse failure is the finding
            problems.append(f"{operation}: context rejected ({type(exc).__name__})")

    if operation == "search":
        for key in SEARCH_KEYS:
            if not isinstance(result.get(key), list):
                problems.append(f"search: result.{key} missing")
    elif operation == "publish":
        if result.get("status") not in {"created", "unchanged"}:
            problems.append(f"publish: rejected ({result.get('reason') or result.get('status')})")
        if not request.get("summary"):
            problems.append("publish: empty summary")
    elif operation == "record":
        event = request.get("measurement") or {}
        outcome = event.get("outcome")
        if outcome not in OUTCOMES:
            problems.append(f"record: outcome {outcome!r} not in enum")
        evidence = json.dumps(event.get("evidence") or {}, ensure_ascii=False).lower()
        restored = "restore_best" in evidence or "restored" in evidence
        if outcome == "passed" and restored:
            problems.append("record: outcome says passed but evidence says restored")
    return problems


def main() -> int:
    run = Path(sys.argv[1]).resolve()
    interval = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    minutes = int(sys.argv[3]) if len(sys.argv) > 3 else 240
    log = run / "logs" / "health.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    deadline = time.time() + minutes * 60
    print(f"watching {run.name} for {minutes} min")

    while time.time() < deadline:
        rows = load_audit(run)
        for row in rows:
            key = str(row.get("request_path"))
            if key in seen:
                continue
            seen.add(key)
            problems = check_operation(row)
            stamp = time.strftime("%H:%M:%S")
            line = f"{stamp} {row.get('operation'):8} {'PASS' if not problems else 'FAIL ' + '; '.join(problems)}"
            with log.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
            print(line)

        kernel = run / "kernel" / "c0-r1" / "kernel_exit.json"
        state = "unknown"
        if kernel.is_file():
            try:
                state = json.loads(kernel.read_text()).get("state") or "unknown"
            except ValueError:
                pass
        ops = {row.get("operation") for row in rows}
        if {"publish", "record"} <= ops or state not in {"running", "unknown"}:
            print(f"stop: ops={sorted(ops)} kernel={state}")
            return 0
        time.sleep(interval)
    print("timeout: still running")
    return 0


if __name__ == "__main__":
    sys.exit(main())
