"""Read an existing Kernel model decision for display, without adjudicating it."""

import json
import logging
from pathlib import Path

from domain_agents.kernel.context import contained, digest
from tuner.domains.result import delivery_status, proposal_refs
from tuner.state.workflow import launch_from_resolved

log = logging.getLogger(__name__)


def observe_kernel_best(run_dir, brief, result, proposals):
    """Missing/broken observation never changes collection or delivery outcomes."""
    if brief.get("domain") != "kernel" or delivery_status(result) not in {"completed", "partial"}:
        return None
    try:
        root = Path(run_dir).resolve()
        workspace = contained(root, brief["process"]["workspace_dir"])
        evidence = contained(workspace, contained(root, brief["process"]["evidence_dir"]))
        def read(path):
            return json.loads(path.read_text(encoding="utf-8"))
        # 新架构：优先读 states/deliver.json（已提交）+ 其指向的末轮 keep verify
        deliver_path = workspace / "states" / "deliver.json"
        if deliver_path.is_file():
            deliver = read(deliver_path)
            if deliver.get("meta", {}).get("status") == "committed":
                verify_ref = deliver.get("results", {}).get("final_e2e_verify_ref")
                throughput = None
                verify_path = None
                if verify_ref:
                    verify_path = contained(workspace, verify_ref)
                    throughput = (read(verify_path).get("results", {}).get("metrics", {})
                                  .get("throughput_qps_median"))
                if throughput is None or len(proposals) != 1 or proposals[0]["kind"] != "config_snapshot":
                    return None
                change = proposals[0]["change"]
                launch = launch_from_resolved({"serve_args": change["serving_flags"], "env": change["env"],
                                               "deployment": {"nodes": brief["identity"]["hardware"]["nodes"]}})
                refs = [deliver_path, *([verify_path] if verify_path else [])]
                return {"throughput": throughput, "accuracy": None, "launch": launch,
                        "proposal_ref": contained(workspace, proposal_refs(result)[0]).relative_to(root).as_posix(),
                        "evidence_refs": [p.relative_to(root).as_posix() for p in refs]}
            return None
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
                "proposal_ref": contained(workspace, proposal_refs(result)[0]).relative_to(root).as_posix(),
                "evidence_refs": [p.relative_to(root).as_posix() for p in refs]}
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, StopIteration):
        log.exception("Kernel model best could not be observed; retaining Workflow best")
        return None
