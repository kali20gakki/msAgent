"""Check invocation receipts, also enforced by the host delivery gate."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from operators.matching import FIELDS
from operators.model import Context, KnowledgeError, encoded


def check(run: Path, audit: Path, *, require_record: bool = False, search_only: bool = False,
          operator_id: str | None = None) -> dict:
    run = run.resolve()
    problems, operations, published, recorded = [], [], set(), set()
    searched = set()
    if not audit.is_file():
        return {"ok": False, "operations": [], "problems": ["no adapter audit found"]}
    try:
        rows = [json.loads(line) for line in audit.read_text(encoding="utf-8").splitlines() if line.strip()]
        for row in rows:
            path = Path(row.get("request_path", "")).resolve()
            if not path.is_relative_to(run):
                continue
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != row.get("request_sha256"):
                problems.append(f"request hash changed: {path}")
                continue
            request = json.loads(raw)
            if search_only and operator_id is not None and request.get("operator_id") != operator_id:
                continue
            operation, result = row.get("operation"), row.get("result") or {}
            if operation == "record-verified":
                continue  # Host evidence is independent of Agent delivery receipts.
            if request.get("operation") != operation or result.get("operation") != operation:
                problems.append("request/result operation mismatch")
                continue
            if request.get("context") is None and operation == "search":
                operations.append("search-methods")
                continue  # Method lookup cannot attest to an implementation query.
            if operation == "get_method":
                continue
            ctx = Context.parse(request["context"])
            identity = encoded({"domain": ctx.domain, "identity": {k: ctx.identity[k] for k in FIELDS}})
            operations.append(operation)
            if operation == "search":
                if not all(isinstance(result.get(key), list) for key in ("candidates", "analogous", "methods")):
                    problems.append("search result incomplete")
                else:
                    searched.add(identity)
                continue
            if identity not in searched:
                problems.append(f"{operation} before search for this context")
            if operation in {"publish", "record"} and result.get("status") not in {"created", "unchanged", "updated"}:
                problems.append(f"{operation} did not succeed")
            if operation == "publish":
                key = (identity, result.get("candidate_id"))
                published.add(key)
                recorded.discard(key)  # Only a subsequent measurement closes a publication.
            elif operation == "record":
                event = request["measurement"]
                if event.get("outcome") == "passed" and event.get("model_verdict") != "kept":
                    problems.append("passed requires explicit kept model disposition")
                cid = event.get("candidate_id")
                if cid:
                    recorded.add((identity, cid))
                if event.get("measurement_id") != result.get("measurement_id"):
                    problems.append("measurement does not match receipt")
        if not searched:
            problems.append("missing successful search")
        if not search_only and require_record and "record" not in operations:
            problems.append("positive delivery requires an attempt record")
        if not search_only and published - recorded:
            problems.append("published candidates missing a matching record")
    except (OSError, ValueError, TypeError, KeyError, KnowledgeError) as exc:
        problems.append(f"invalid audit/request: {exc}")
    return {"ok": not problems, "operations": operations, "problems": problems}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--require-record", action="store_true")
    parser.add_argument("--search-only", action="store_true")
    parser.add_argument("--operator-id")
    args = parser.parse_args()
    audit = args.audit or args.run_dir.resolve().parents[1] / "adapter-audit/experience.jsonl"
    result = check(args.run_dir, audit, require_record=args.require_record, search_only=args.search_only,
                   operator_id=args.operator_id)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
