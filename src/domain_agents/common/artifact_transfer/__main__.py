"""CLI entry: python -m domain_agents.common.artifact_transfer --request plan.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .contract import RECEIPT_VERSION, TransferError, exit_code, load_plan
from .engine import execute
from . import evidence


def _write_output(receipt, output):
    if output:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(receipt, ensure_ascii=False, sort_keys=True,
                                   indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"status": receipt.get("status"),
                          "evidence_ref": receipt.get("evidence_ref")}, ensure_ascii=False))
        return
    print(json.dumps(receipt, ensure_ascii=False, sort_keys=True))


def _attach_evidence(plan, receipt):
    directory = plan.get("evidence_dir") if isinstance(plan, dict) else None
    if directory:
        receipt["evidence_ref"] = evidence.write(directory, receipt)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True, help="frozen transfer plan JSON")
    parser.add_argument("--plan-sha256", help="expected canonical plan digest")
    parser.add_argument("--output", help="write the full receipt to this file")
    args = parser.parse_args(argv)
    plan = None
    try:
        plan = load_plan(args.request, args.plan_sha256)
        receipt = _attach_evidence(plan, execute(plan))
        _write_output(receipt, args.output)
        return 0
    except TransferError as error:
        receipt = {
            "schema_version": RECEIPT_VERSION,
            "transfer_id": plan.get("transfer_id") if isinstance(plan, dict) else None,
            "mode": plan.get("mode") if isinstance(plan, dict) else None,
            "status": "FAILED",
            "error": {"code": error.code, "message": error.message},
            **error.details,
        }
        try:
            _attach_evidence(plan, receipt)
        except OSError:
            pass
        _write_output(receipt, args.output)
        return exit_code(error)
    except (OSError, ValueError, KeyError, TypeError) as error:
        receipt = {
            "schema_version": RECEIPT_VERSION,
            "transfer_id": None,
            "mode": None,
            "status": "FAILED",
            "error": {"code": "INVALID_PLAN", "message": str(error)[:300]},
        }
        _write_output(receipt, args.output)
        return exit_code(TransferError("INVALID_PLAN"))


if __name__ == "__main__":
    sys.exit(main())
