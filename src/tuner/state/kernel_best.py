"""Read an existing Kernel model decision for display, without adjudicating it."""

import json
import logging
from pathlib import Path

from domain_agents.kernel.context import contained, digest
from tuner.state.workflow import launch_from_resolved

log = logging.getLogger(__name__)


def observe_kernel_best(run_dir, brief, result, proposals):
    """Missing/broken observation never changes collection or delivery outcomes."""
    if brief.get("domain") != "kernel" or result.get("status") not in {"completed", "partial"}:
        return None
    try:
        root = Path(run_dir).resolve()
        workspace = contained(root, brief["process"]["workspace_dir"])
        evidence = contained(workspace, contained(root, brief["process"]["evidence_dir"]))
        def read(path):
            return json.loads(path.read_text(encoding="utf-8"))
        decision_path = evidence / "workflow/decision-receipt.json"
        if not decision_path.exists():
            return None
        receipt = read(decision_path)
        verdict = receipt["verdict"]
        if verdict["action"] != "stop" or not verdict["best_round"]:
            return None
        history = read(evidence / "workflow/model-history.json")
        delivery = read(evidence / "invocation_receipt.json")
        if (receipt["brief_sha256"] != digest(brief) or receipt["history_sha256"] != digest(history)
                or verdict != read(evidence / "workflow/decision.json")
                or delivery["result_sha256"] != digest(result) or delivery["sdk_status"] != "completed"
                or (delivery.get("independent_review") or {}).get("verdict") != "approve"
                or len(proposals) != 1 or proposals[0]["kind"] != "config_snapshot"):
            raise ValueError("model decision does not match the delivered result")
        record = next(r for r in history if r["round"] == verdict["best_round"])
        change = proposals[0]["change"]
        launch = launch_from_resolved({"serve_args": change["serving_flags"], "env": change["env"],
                                       "deployment": {"nodes": brief["identity"]["hardware"]["nodes"]}})
        refs = [decision_path, evidence / "workflow/model-history.json", evidence / "invocation_receipt.json"]
        return {"throughput": record["metrics"]["throughput_qps"], "accuracy": None, "launch": launch,
                "proposal_ref": contained(workspace, result["proposals"][0]).relative_to(root).as_posix(),
                "evidence_refs": [p.relative_to(root).as_posix() for p in refs]}
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, StopIteration):
        log.exception("Kernel model best could not be observed; retaining Workflow best")
        return None
