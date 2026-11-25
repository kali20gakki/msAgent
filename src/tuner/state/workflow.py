"""Project the Coordinator's control state into a portable, atomic JSON snapshot.

Like Hyperloom SharedState, this module owns serialization and one save entry.
The database and phase machine remain authoritative; domain claims are not gains.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import re
from pathlib import Path

from tuner.state.artifacts import atomic_write_json

log = logging.getLogger(__name__)
SCHEMA_VERSION = 1
_RUNTIME_ARGS = {"port", "host"}
_PARALLEL_ARGS = {"tensor-parallel-size": "tp", "data-parallel-size": "dp",
                  "pipeline-parallel-size": "pp"}


def _read(path: Path) -> dict:
    if not path.exists():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def launch_from_resolved(resolved: dict) -> dict:
    """Use the existing launch parser, excluding ephemeral and private values."""
    from tuner.domains.brief import serving_flags_from_command

    flags = serving_flags_from_command(resolved.get("serve_command"))
    if not flags:
        flags = {k.replace("_", "-"): v for k, v in resolved.get("serve_args", {}).items()}
    parallel = {"nodes": None, "tp": None, "dp": None, "pp": None, "ep": None}
    for name, short in _PARALLEL_ARGS.items():
        parallel[short] = flags.pop(name, None)
    parallel["tp"] = parallel["tp"] or resolved.get("tensor_parallel_size")
    deployment = resolved.get("deployment")
    if isinstance(deployment, dict):
        parallel["nodes"] = len(deployment.get("nodes", [])) or None
    elif resolved.get("npu_devices") is not None:
        parallel["nodes"] = 1
    # EP size is not independently inferable from the enable-expert-parallel flag.
    private = re.compile(r"(?:^|[-_])(?:api[-_]key|hf[-_]token|access[-_]token|auth[-_]token|password|secret)(?:$|[-_])|^token$", re.I)
    args = {k: v for k, v in flags.items() if k not in _RUNTIME_ARGS and not private.search(k)}
    runtime_env = {"HOME", "TMPDIR", "TRITON_CACHE_DIR", "ASCEND_RT_VISIBLE_DEVICES",
                   "NPU_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "PYTHONPATH", "PATH", "LD_LIBRARY_PATH"}
    env = {k: v for k, v in resolved.get("env", {}).items() if k not in runtime_env
           and not re.search(r"(?:^|_)(?:TOKEN|KEY|SECRET|PASSWORD)(?:_|$)", k, re.I)}
    # Multi-service topology remains in its frozen recipe; a single argv is not a PD plan.
    return {"parallel": parallel, "args": args, "env": env, "pd": None}


def contract_from_resolved(resolved: dict) -> dict:
    launch = launch_from_resolved(resolved)
    perf = (resolved.get("aisbench_args") or {}).get("perf") or {}
    args = launch["args"]
    return {"model": resolved.get("model_path"), "framework": "vllm",
            "precision": args.get("dtype"), "isl": perf.get("input_len"),
            "osl": perf.get("output_len"), "conc": perf.get("batch_size"),
            "max_model_len": args.get("max-model-len"), "parallel": launch["parallel"]}


class WorkflowState:
    """The Workflow snapshot; only Coordinator calls save after authoritative writes."""

    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)
        self.path = self.run_dir / "state.json"

    def load_or_init(self) -> dict:
        value = _read(self.path)
        initial = {"schema_version": SCHEMA_VERSION, "contract": None,
                   "baseline_tput": None, "baseline_accuracy": None,
                   "baseline_config_path": None, "current_best": None,
                   "optimization_stack": [], "cumulative_gain_validated": None}
        if self.path.exists():
            if isinstance(value.get("stages"), list) and value.keys() <= {"stages", "current_stage", "status", "updated_at"}:
                return {**initial, **value}
            if value.get("schema_version") != SCHEMA_VERSION or not initial.keys() <= value.keys():
                raise ValueError("unsupported or incomplete Workflow state schema")
            return value
        return initial

    def save(self, phase: dict, *, best_records=(), current_step=None) -> dict:
        from tuner.phases.model import PhaseState

        if set(phase) - set(PhaseState().to_dict()):
            raise ValueError("Workflow progress accepts only phase fields")
        state = self.load_or_init()
        resolved = _read(self.run_dir / "baseline/resolved.json")
        if resolved:
            contract = contract_from_resolved(resolved)
            if state["contract"] is not None and state["contract"] != contract:
                raise ValueError("frozen Workflow contract differs from baseline/resolved.json")
            state["contract"] = contract
        baseline = _read(self.run_dir / "baseline/baseline.json")
        tput = baseline.get("throughput_median")
        if resolved and isinstance(tput, (int, float)) and not isinstance(tput, bool) and tput > 0:
            if state["baseline_tput"] is not None and state["baseline_tput"] != tput:
                raise ValueError("original baseline changed; preserve its measurement before rebuilding")
            accuracy = (baseline.get("gpqa") or {}).get("accuracy_pct")
            state.update(baseline_tput=tput, baseline_accuracy=accuracy,
                         baseline_config_path="baseline/resolved.json")
            if state["current_best"] is None:
                state["current_best"] = {"throughput": tput, "accuracy": accuracy,
                                         "launch": launch_from_resolved(resolved)}
                state["cumulative_gain_validated"] = 0.0
        for best in best_records:
            throughput = best["throughput"]
            if (type(throughput) not in {int, float} or not math.isfinite(throughput) or throughput <= 0
                    or not best["evidence_refs"] or not best["proposal_ref"]):
                raise ValueError("invalid observed Workflow best")
            entry = {key: copy.deepcopy(best[key]) for key in ("proposal_ref", "evidence_refs")}
            if state["baseline_tput"] is None or entry in state["optimization_stack"]:
                continue
            state["current_best"] = {key: copy.deepcopy(best[key]) for key in ("throughput", "accuracy", "launch")}
            state["optimization_stack"].append(entry)
            # Agent deliveries use their own benchmark. Only the post-run verifier
            # can compare its matching AISBench work order with this baseline.
            state["cumulative_gain_validated"] = (
                None if baseline.get("metric_stage") in ("stable", "total")
                else (best["throughput"] / state["baseline_tput"] - 1) * 100
            )
        state.update(copy.deepcopy(phase))
        state["current_step"] = current_step
        atomic_write_json(self.path, state)
        return state

    def refresh(self, phase: dict, *, best_records=(), current_step=None) -> None:
        """A display failure must not suppress task cleanup or alter adjudication."""
        try:
            self.save(phase, best_records=best_records, current_step=current_step)
        except (OSError, ValueError, KeyError, TypeError):
            log.exception("Workflow state snapshot could not be refreshed: %s", self.path)
