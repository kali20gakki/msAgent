"""Experiment-only CLI adapter; no dependency on tuner or Agent SDK.

Run with the standalone operators package alongside this file. Requests are JSON;
the caller supplies complete context and test evidence. Agent writes are unverified.
"""

import argparse
import hashlib
import json
from pathlib import Path

from operators import KnowledgeError, Ledger, MethodCards, OperatorKnowledge
from operators.io import atomic
from operators.model import fingerprint, domain


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    request_bytes = args.request.read_bytes()
    request = json.loads(request_bytes)
    operation = request["operation"]
    context = request.get("context")
    scope = domain(request.get("domain", context.get("domain") if isinstance(context, dict) else None))
    if context is not None and scope != context.get("domain"):
        raise KnowledgeError("request/context domain mismatch")
    kb = OperatorKnowledge(args.root, domain_name=scope)
    if operation == "search" and context is None:
        result = kb.discover(request.get("query", ""), request.get("observed", {}),
                             domain=scope, include_unknown=request.get("include_unknown", False),
                             limit=request.get("limit", 5))
    elif operation == "search":
        options = {
            key: request[key]
            for key in ("limit", "include_analogous", "expand_analogous", "cursor", "query", "include_methods")
            if key in request
        }
        result = kb.search(context, **options)
    elif operation == "get_method":
        result = MethodCards(args.root, domain_name=scope).get(request["method_id"], domain=scope, revision=request.get("revision"))
        if result is None:
            raise KnowledgeError("method not found")
        result["evidence"] = kb.method_evidence(scope, request["method_id"], int(result["head"]["revision"]))
    elif operation == "publish":
        files = {name: Path(path).read_bytes() for name, path in request["files"].items()}
        result = kb.publish(
            context,
            files,
            requirements=request["requirements"],
            summary=request.get("summary", ""),
            provenance=request.get("provenance"),
        )
    elif operation == "record":
        event = dict(request["measurement"])
        event.pop("verified", None)
        event.pop("verification", None)
        if event.get("outcome") == "passed" and event.get("model_verdict") != "kept":
            raise KnowledgeError("passed requires model_verdict=kept; otherwise record no_gain")
        result = kb.record(context, **event, verified=False)
    elif operation == "materialize":
        result = kb.materialize(context, request["candidate_id"], Path(request["destination"]))
    else:
        raise ValueError("unknown operation: " + operation)
    result = {"operation": operation, **result}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic(args.output, result)
    Ledger(args.root.parent / "adapter-audit").record(
        {
            "event_id": fingerprint(
                {
                    "request_path": str(args.request.resolve()),
                    "request_sha256": hashlib.sha256(request_bytes).hexdigest(),
                    "result": result,
                }
            ),
            "operation": operation,
            "request_path": str(args.request.resolve()),
            "request_sha256": hashlib.sha256(request_bytes).hexdigest(),
            "result": result,
        }
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
