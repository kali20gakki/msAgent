"""Host-only verification of immutable harness files before measurement writeback.

--trust-harness acknowledges that the host checked actual execution and source
identity. This CLI checks file hashes, precision, timings and model disposition;
it cannot establish process isolation or prove a harness executed on an NPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from operators import Context, KnowledgeError, Ledger, OperatorKnowledge
from operators.io import atomic, inside
from operators.model import fingerprint, identifier, number, relative_name


def _field(document, path):
    for part in path.split("."):
        document = document[part]
    return document


def verify(request: dict, files: dict | None = None) -> dict:
    spec = request["verification"]
    workspace = Path(spec["workspace"]).resolve()
    evidence = {}
    documents = {}
    if files is not None:
        artifacts = spec.get("artifacts")
        if not isinstance(artifacts, dict) or set(artifacts) != set(files):
            raise KnowledgeError("verification.artifacts must bind every published file to its tested snapshot")
        evidence["artifacts"] = {}
        for name, relative in artifacts.items():
            path = inside(workspace, workspace / relative_name(relative))
            raw = path.read_bytes()
            checksum = hashlib.sha256(raw).hexdigest()
            if checksum != files[name]["sha256"] or len(raw) != files[name]["bytes"]:
                raise KnowledgeError("tested artifact differs from published candidate")
            evidence["artifacts"][name] = {"path": str(path), "sha256": checksum}
    for kind in ("timing", "model"):
        entry = spec[kind]
        path = inside(workspace, workspace / relative_name(entry["path"]))
        raw = path.read_bytes()
        checksum = hashlib.sha256(raw).hexdigest()
        if checksum != identifier(entry["sha256"]):
            raise KnowledgeError(f"{kind} evidence hash differs")
        documents[kind] = json.loads(raw)
        evidence[kind] = {"path": str(path), "sha256": checksum}
    timing = documents["timing"]
    task = request["context"]["case"]
    if timing.get("boundary") != request["context"]["measurement"]["boundary"]:
        raise KnowledgeError("timing report must measure the complete chain boundary")
    if _field(timing, spec["timing"]["precision_field"]) is not True:
        raise KnowledgeError("harness precision must pass")
    baseline = number(_field(timing, spec["timing"]["baseline_field"]), "baseline_us")
    candidate = number(_field(timing, spec["timing"]["candidate_field"]), "candidate_us")
    directive = _field(documents["model"], spec["model"]["directive_field"])
    if directive not in {"keep", "restore_best"}:
        raise KnowledgeError("model decision must be final keep or restore_best")
    verdict = "kept" if directive == "keep" else "restored"
    return {
        "baseline_us": baseline,
        "candidate_us": candidate,
        "outcome": "passed" if verdict == "kept" else "no_gain",
        "model_verdict": verdict,
        "evidence": evidence,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trust-harness", action="store_true")
    args = parser.parse_args()
    if not args.trust_harness:
        raise KnowledgeError("host verification requires --trust-harness")
    raw = args.request.read_bytes()
    request = json.loads(raw)
    ctx = Context.parse(request["context"])
    kb = OperatorKnowledge(args.root, domain_name=ctx.domain)
    # Resolve and hash-check the complete implementation before accepting metrics.
    document = kb._candidate(request["candidate_id"], materials=True)
    verified = verify(request, document["definition"]["files"])
    verified["evidence"].update(verified_by="host_record.py", host_attested_execution=True)
    result = kb.record(
        request["context"],
        measurement_id=request["measurement_id"],
        methods=request.get("methods", []),
        verification={"by": "host_record.py", "reports": verified["evidence"]},
        candidate_id=request["candidate_id"],
        verified=True,
        **verified,
    )
    payload = {"operation": "record-verified", **result}
    atomic(args.output, payload)
    Ledger(args.root.parent / "adapter-audit").record(
        {
            "event_id": fingerprint(
                {
                    "request_path": str(args.request.resolve()),
                    "request_sha256": hashlib.sha256(raw).hexdigest(),
                    "result": payload,
                }
            ),
            "operation": "record-verified",
            "request_path": str(args.request.resolve()),
            "request_sha256": hashlib.sha256(raw).hexdigest(),
            "result": payload,
        }
    )
    print(json.dumps(payload))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (KnowledgeError, OSError, ValueError, KeyError, TypeError) as exc:
        print(f"rejected: {exc}", file=sys.stderr)
        sys.exit(1)
