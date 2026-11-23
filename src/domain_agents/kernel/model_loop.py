"""Kernel-local candidate accounting and verified model-loop termination."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import runpy
from functools import lru_cache
from pathlib import Path

from .context import contained, digest
from .contracts import ContractError, atomic_json, read_json
from .config import load_config

RESERVE_SECONDS = 120
NORMAL_STATUSES = {"completed", "partial", "exhausted"}
OPEN_STATUSES = {"pending", "blocked"}
CLOSED_STATUSES = {"tested", "out_of_scope", "unavailable_source"}
OUTCOMES = {"gain", "no_gain", "precision_failed", "execution_failed"}
EVALUATOR = (Path(__file__).resolve().parents[1] / "common/skills/tuner/"
             "tuner-workflow-controller/scripts/tuner_workflow_eval.py")
# D 段自测锚（相对 evidence/workflow/）：aisbench-agent 同量具测得的 original 性能与整网精度。
ANCHOR = "baseline/anchor.json"
ACCURACY_TOLERANCE_PP = 1e-9


def _directory(context):
    return context.writable(context.evidence / "workflow")


def requires_model_loop(context):
    directory = _directory(context)
    return context.brief["resource_grant"] is not None or any(
        (directory / name).exists() for name in ("candidates.json", "model-history.json"))


def _text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"model loop requires nonempty {field}")
    return value


def _evidence(context, refs, fingerprints):
    if not isinstance(refs, list) or not refs:
        raise ContractError("model loop requires nonempty evidence references")
    paths = []
    for ref in refs:
        _text(ref, "evidence path")
        if Path(ref).is_absolute() or ".." in ref.replace("\\", "/").split("/"):
            raise ContractError("model loop evidence must be relative to evidence_dir")
        path = contained(context.evidence, ref)
        if not path.is_file() or not path.stat().st_size:
            raise ContractError(f"model loop evidence missing or empty: {ref}")
        fingerprints[path.relative_to(context.evidence).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
        paths.append(path)
    return paths


def _candidates(context, ledger, fingerprints):
    if ledger.get("schema_version") != 1:
        raise ContractError("model loop candidate schema_version must be 1")
    _text(ledger.get("implementation"), "implementation fingerprint")
    coverage = ledger.get("coverage")
    if not isinstance(coverage, list):
        raise ContractError("model loop requires profiling coverage")
    nodes = (context.brief["resource_grant"] or context.brief["identity"]["hardware"])["nodes"]
    required = {(n["host"], card) for n in nodes for card in n["cards"]}
    covered = set()
    for entry in coverage:
        if not isinstance(entry, dict) or entry.get("status") not in {"profiled", "unknown"}:
            raise ContractError("invalid profiling coverage entry")
        cards = entry.get("cards")
        if not isinstance(entry.get("host"), str) or not isinstance(cards, list) or any(
                type(card) is not int for card in cards):
            raise ContractError("profiling coverage requires host and integer cards")
        pairs = {(entry["host"], card) for card in cards}
        if not pairs or not pairs.issubset(required):
            raise ContractError("profiling coverage references an ungranted node/card")
        if entry["status"] == "profiled":
            _evidence(context, entry.get("evidence"), fingerprints)
            covered.update(pairs)
    candidates = ledger.get("candidates")
    if not isinstance(candidates, list):
        raise ContractError("model loop candidates must be an array")
    seen, remaining = set(), 0
    for entry in candidates:
        if not isinstance(entry, dict):
            raise ContractError("invalid model loop candidate")
        candidate_id = _text(entry.get("id"), "candidate id")
        if candidate_id in seen:
            raise ContractError("duplicate model loop candidate id")
        seen.add(candidate_id)
        _text(entry.get("reason"), "candidate reason")
        status = _text(entry.get("status"), "candidate status")
        if status in OPEN_STATUSES:
            remaining += 1
        elif status in CLOSED_STATUSES:
            paths = _evidence(context, entry.get("evidence"), fingerprints)
            if status == "tested":
                # A prose ceiling estimate is not a completed candidate test.
                trials = [read_json(path) for path in paths if path.suffix == ".json"]
                trials = [trial for trial in trials if trial.get("candidate_id") == candidate_id
                          and isinstance(trial.get("outcome"), str) and trial["outcome"] in OUTCOMES]
                if not trials:
                    raise ContractError(f"tested candidate {candidate_id} requires a trial JSON")
                for trial in trials:
                    _evidence(context, trial.get("artifacts"), fingerprints)
        else:
            raise ContractError(f"invalid candidate status: {status}; use pending/blocked until evidenced")
    # Partial PD/rank coverage is unknown, never an empty search space.
    return remaining if required.issubset(covered) else None


def _inputs(context):
    directory = _directory(context)
    ledger = read_json(directory / "candidates.json")
    history = json.loads((directory / "model-history.json").read_text(encoding="utf-8"))
    if not isinstance(history, list):
        raise ContractError("model-history must be a JSON array")
    fingerprints = {}
    remaining = _candidates(context, ledger, fingerprints)
    return ledger, history, remaining, fingerprints


def _number(value, field, *, positive=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
            or value < 0 or (positive and value == 0)):
        raise ContractError(f"model loop requires a {'positive' if positive else 'nonnegative'} finite {field}")
    return float(value)


def _accuracy(context, entry, field, fingerprints):
    """整网精度读数：评测器的百分制 accuracy＋样本数＋输出上限与截断数＋validity＋原生证据引用。

    AISBench 不记录结束原因；截断数由子代理按 tokenizer 重新计数（输出达到 max_out_len 即截断），
    思考型模型在过小的 max_out_len 下几乎全部截断在思考中途，读数退化为随机水平。
    """
    if not isinstance(entry, dict):
        raise ContractError(f"model loop requires {field} as an object")
    value = _number(entry.get("value"), f"{field}.value")
    if value > 100:
        raise ContractError(f"{field}.value must be a 0-100 percentage")
    samples = entry.get("num_samples")
    if type(samples) is not int or samples < 1:
        raise ContractError(f"{field}.num_samples must be a positive integer")
    max_out_len = entry.get("max_out_len")
    if type(max_out_len) is not int or max_out_len < 1:
        raise ContractError(f"{field}.max_out_len must be a positive integer")
    truncated = entry.get("truncated_samples")
    if type(truncated) is not int or not 0 <= truncated <= samples:
        raise ContractError(f"{field}.truncated_samples must be an integer within 0..num_samples")
    validity = _text(entry.get("validity"), f"{field}.validity")
    _evidence(context, entry.get("evidence"), fingerprints)
    return {"value": value, "num_samples": samples, "max_out_len": max_out_len,
            "truncated_samples": truncated, "truncated_pct": truncated / samples * 100, "validity": validity}


def _anchor(context, fingerprints, required, max_truncated_pct):
    """D 段经 aisbench-agent（deploy-eval-v2）自测的 original 锚：性能指标与整网精度。

    deploy-eval-v2 的 perf 口径与脊柱基线不同（ignore_eos/seed 不可配），因此判定器的
    original 不再取 brief 里脊柱测的基线，而取本角色同一量具的自测值。
    """
    path = _directory(context) / ANCHOR
    if not path.exists():
        if required:
            raise ContractError(f"model measurements require the D-phase anchor workflow/{ANCHOR}")
        return None
    anchor = read_json(path)
    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    fingerprints[path.relative_to(context.evidence).as_posix()] = sha256
    if anchor.get("schema_version") != 1:
        raise ContractError("anchor schema_version must be 1")
    metrics = anchor.get("metrics")
    if not isinstance(metrics, dict) or not metrics:
        raise ContractError("anchor requires measured metrics")
    for key, value in metrics.items():
        _number(value, f"anchor metric {key}", positive=True)
    noise = anchor.get("noise_band_pct")
    if noise is not None:
        _number(noise, "anchor noise_band_pct")
    _evidence(context, anchor.get("evidence"), fingerprints)
    accuracy = _accuracy(context, anchor.get("accuracy"), "anchor.accuracy", fingerprints)
    if accuracy["validity"] != "VERIFIED":
        raise ContractError("anchor accuracy must be VERIFIED before it can gate candidates")
    if accuracy["truncated_pct"] > max_truncated_pct + ACCURACY_TOLERANCE_PP:
        raise ContractError(
            f"anchor accuracy has {accuracy['truncated_samples']}/{accuracy['num_samples']} outputs truncated at "
            f"max_out_len={accuracy['max_out_len']} (limit {max_truncated_pct}%); raise max_out_len within the "
            "served max-model-len and re-measure, or report needs_input")
    return {"metrics": metrics, "noise_band_pct": noise, "accuracy": accuracy["value"],
            "num_samples": accuracy["num_samples"], "max_out_len": accuracy["max_out_len"],
            "truncated_samples": accuracy["truncated_samples"], "sha256": sha256}


def _loop_config(context, history, fingerprints):
    """冻结配置＋自测锚：判定器读到的 baseline/judge/noise 全部换成同量具口径。"""
    config = load_config(context)
    anchor = _anchor(context, fingerprints, required=bool(history),
                     max_truncated_pct=config["options"]["accuracy_max_truncated_pct"])
    if anchor is None:
        return config, None
    brief = copy.deepcopy(config["brief"])
    reference = brief["baseline_reference"]
    judge = dict(config["judge"])
    metric = judge["metric"]
    if metric not in anchor["metrics"]:
        raise ContractError(f"anchor lacks the judge metric {metric}")
    for axis in brief["objective"]["constraints"].get("no_regression_axes", []):
        key = f"{axis}_ms" if axis in {"ttft", "tpot", "itl"} else axis
        if key not in anchor["metrics"]:
            raise ContractError(f"anchor lacks the no-regression axis {key}")
    # 锚一经有模型测量即冻结：每条记录绑定其测量时的锚，就地重建锚会让旧读数
    # 静默换基线比较（best_round/无提升计数随之漂移），因此拒绝判定。
    for record in history:
        if isinstance(record, dict) and record.get("anchor_sha256") != anchor["sha256"]:
            raise ContractError(f"model-history round {record.get('round')} anchor_sha256 does not match "
                                f"workflow/{ANCHOR}; the anchor is frozen once model measurements exist")
    # 目标随锚等比换算：脊柱口径的绝对目标在新量具上按同一相对幅度生效。
    spine = _number(reference["metrics"].get(metric), f"brief baseline {metric}", positive=True)
    judge["value"] = judge["value"] * anchor["metrics"][metric] / spine
    reference["metrics"] = dict(anchor["metrics"])
    if anchor["noise_band_pct"] is not None:
        reference["noise_band_pct"] = max(reference["noise_band_pct"], anchor["noise_band_pct"])
    brief["measurement_protocol"]["judge"] = judge
    return dict(config, brief=brief, judge=judge, anchor=anchor), anchor


def _gate_accuracy(context, history, anchor, max_drop, max_truncated_pct, fingerprints):
    """每次 Q 复验的整网精度门：未核验、下降超阈值或截断超限即按精度失败回退。

    样本数或 max_out_len 与锚不同属于口径不可比，直接拒绝判定；候选截断超限则按精度
    失败处理——输出失控写满长度本身就是候选劣化的常见症状，拒收会让这类失败无法记账。
    """
    gated, rounds = [], []
    for record in history:
        record = dict(record)
        entry = {"round": record.get("round"), "accuracy": None, "drop_pp": None,
                 "truncated_pct": None, "validity": None, "pass": None}
        if record.get("precision_pass") is True:
            label = f"round {record.get('round')} accuracy"
            reading = _accuracy(context, record.get("accuracy"), label, fingerprints)
            if reading["num_samples"] != anchor["num_samples"]:
                raise ContractError(f"{label} covers {reading['num_samples']} samples, "
                                    f"anchor covers {anchor['num_samples']}; accuracy is not comparable")
            if reading["max_out_len"] != anchor["max_out_len"]:
                raise ContractError(f"{label} used max_out_len={reading['max_out_len']}, anchor used "
                                    f"{anchor['max_out_len']}; accuracy is not comparable")
            drop = anchor["accuracy"] - reading["value"]
            # 百分制读数相减有浮点误差（跨二进制阶时如 64.4-61.4 > 3.0）：恰在阈值上的下降按通过处理。
            passed = (reading["validity"] == "VERIFIED" and drop <= max_drop + ACCURACY_TOLERANCE_PP
                      and reading["truncated_pct"] <= max_truncated_pct + ACCURACY_TOLERANCE_PP)
            entry.update(accuracy=reading["value"], drop_pp=drop, truncated_pct=reading["truncated_pct"],
                         validity=reading["validity"], **{"pass": passed})
            if not passed:
                record["precision_pass"] = False
        gated.append(record)
        rounds.append(entry)
    return gated, {"anchor": anchor["accuracy"], "max_drop_pp": max_drop,
                   "max_out_len": anchor["max_out_len"], "max_truncated_pct": max_truncated_pct, "rounds": rounds}


@lru_cache(maxsize=1)
def _evaluator():
    return runpy.run_path(str(EVALUATOR))["evaluate"]


def _verdict(context, history, remaining, budget_exhausted, config, fingerprints):
    gate = None
    gated = history
    if config.get("anchor") is not None:
        gated, gate = _gate_accuracy(context, history, config["anchor"],
                                     config["options"]["accuracy_max_drop_pp"],
                                     config["options"]["accuracy_max_truncated_pct"], fingerprints)
    verdict = _evaluator()(config["brief"], gated, checkpoint={
        "candidates_remaining": remaining, "budget_exhausted": budget_exhausted})
    if gate is not None:
        verdict["accuracy_gate"] = gate
    path = _directory(context) / "operator-attempts.json"
    account = read_json(path) if path.exists() else {"attempts": []}
    attempts = account.get("attempts")
    if not isinstance(attempts, list):
        raise ContractError("operator attempts must be an array")
    no_gain, assigned = 0, []
    options = config["options"]
    threshold = max(options["no_gain_pct"], config["brief"]["baseline_reference"]["noise_band_pct"])
    judge = config["judge"]
    best = config["brief"]["baseline_reference"]["metrics"][judge["metric"]]
    by_round = {r["round"]: r for r in history} if verdict["action"] != "blocked" else {}
    for index, attempt in enumerate(attempts, 1):
        if (not isinstance(attempt, dict) or type(attempt.get("attempt")) is not int
                or attempt["attempt"] != index or not isinstance(attempt.get("candidate_id"), str)):
            raise ContractError("operator attempts must have contiguous numbers and candidate IDs")
        if attempt.get("state") != "completed":
            raise ContractError("finish the running operator attempt before model delivery/evaluation")
        trial = read_json(_evidence(context, [attempt.get("trial")], fingerprints)[0])
        if trial.get("candidate_id") != attempt["candidate_id"] or trial.get("outcome") not in OUTCOMES:
            raise ContractError("operator attempt trial does not match candidate/outcome")
        _evidence(context, trial.get("artifacts"), fingerprints)
        numbers = attempt.get("model_rounds")
        if not isinstance(numbers, list) or any(type(n) is not int or n < 1 or n > len(history) for n in numbers):
            raise ContractError("invalid operator attempt model_rounds")
        assigned.extend(numbers)
        after = best
        if numbers and verdict["action"] != "blocked":
            best_round = verdict["rounds"][numbers[-1] - 1]["best_round"]
            if best_round:
                after = by_round[best_round]["metrics"][judge["metric"]]
        # Aggregate the retained model gain over this whole operator task.
        # Repeated measurements and operator-only speedups do not reset the count.
        gain = ((best - after) if judge["op"] in {"<", "<="} else (after - best)) / best * 100
        improved = gain > threshold
        best = after
        no_gain = 0 if improved else no_gain + 1
    if assigned != list(range(1, len(history) + 1)) and (
            attempts or options["max_rounds"] is not None or options["no_gain_rounds"] is not None):
        raise ContractError("each model measurement must belong to exactly one completed operator attempt")
    if options["max_rounds"] is not None or options["no_gain_rounds"] is not None:
        ledger = read_json(_directory(context) / "candidates.json")
        accounted = {a["candidate_id"] for a in attempts}
        if any(c["status"] == "tested" and c["id"] not in accounted for c in ledger["candidates"]):
            raise ContractError("tested candidates require a completed operator attempt, including local failures")
    verdict.update(operator_attempts=len(attempts), consecutive_no_gain_operators=no_gain)
    if verdict["action"] == "continue":
        reason = ("max_rounds" if options["max_rounds"] is not None and len(attempts) >= options["max_rounds"]
                  else "no_gain" if options["no_gain_rounds"] is not None and no_gain >= options["no_gain_rounds"]
                  else None)
        if reason:
            verdict.update(action="stop", directive="restore_best", stop_reason=reason)
    return verdict


def start_operator(context, candidate_id):
    verdict = evaluate_model_loop(context)
    if verdict["action"] != "continue":
        raise ContractError(f"cannot start another operator: {verdict['action']} / {verdict.get('stop_reason')}")
    ledger = read_json(_directory(context) / "candidates.json")
    if not any(c["id"] == candidate_id and c["status"] in OPEN_STATUSES for c in ledger["candidates"]):
        raise ContractError("operator must be a pending/blocked candidate in the current ledger")
    path = _directory(context) / "operator-attempts.json"
    account = read_json(path) if path.exists() else {"attempts": []}
    entry = {"attempt": len(account["attempts"]) + 1, "candidate_id": candidate_id, "state": "running"}
    account["attempts"].append(entry)
    atomic_json(path, account)
    return entry


def finish_operator(context, trial_ref, model_rounds):
    path = _directory(context) / "operator-attempts.json"
    account = read_json(path)
    if not account.get("attempts") or account["attempts"][-1]["state"] != "running":
        raise ContractError("no running operator attempt")
    entry = account["attempts"][-1]
    fingerprints = {}
    trial = read_json(_evidence(context, [trial_ref], fingerprints)[0])
    if trial.get("candidate_id") != entry["candidate_id"] or trial.get("outcome") not in OUTCOMES:
        raise ContractError("trial candidate/outcome does not match the running attempt")
    _evidence(context, trial.get("artifacts"), fingerprints)
    history = json.loads((_directory(context) / "model-history.json").read_text(encoding="utf-8"))
    assigned = [n for a in account["attempts"][:-1] for n in a["model_rounds"]]
    if (not isinstance(model_rounds, list) or any(type(n) is not int for n in model_rounds)
            or assigned + model_rounds != list(range(1, len(history) + 1))):
        raise ContractError("model_rounds must assign all new measurements exactly once in order")
    if trial["outcome"] == "gain" and not model_rounds:
        raise ContractError("operator gain is not a model gain; attach model measurements or report no_gain")
    entry.update(state="completed", trial=trial_ref, model_rounds=model_rounds)
    atomic_json(path, account)
    return entry


def evaluate_model_loop(context):
    """Compute candidate count and wall-clock budget; never consume claimed totals."""
    ledger, history, remaining, fingerprints = _inputs(context)
    directory = _directory(context)
    registry_path = directory / "candidate-registry.json"
    registry = read_json(registry_path) if registry_path.exists() else {}
    previous = set(registry.get(ledger["implementation"], []))
    current = {entry["id"] for entry in ledger["candidates"]}
    if not previous.issubset(current):
        raise ContractError("model loop cannot remove previously registered candidates from the same implementation")
    registry[ledger["implementation"]] = sorted(current)
    atomic_json(registry_path, registry)
    remaining_s = context.remaining(allow_expired=True)
    budget = remaining_s <= RESERVE_SECONDS
    config, _ = _loop_config(context, history, fingerprints)
    verdict = _verdict(context, history, remaining, budget, config, fingerprints)
    atomic_json(directory / "effective-kernel-config.json", {k: v for k, v in config.items() if k != "brief"})
    atomic_json(directory / "decision.json", verdict)
    receipt = {"brief_sha256": digest(context.brief), "ledger_sha256": digest(ledger),
               "history_sha256": digest(history), "evidence_sha256": fingerprints,
               "config_sha256": digest(config), "attempts_sha256": _attempts_digest(context),
               "evaluator_sha256": hashlib.sha256(EVALUATOR.read_bytes()).hexdigest(),
               "candidates_remaining": remaining, "budget_exhausted": budget,
               "remaining_s": remaining_s, "verdict": verdict}
    atomic_json(directory / "decision-receipt.json", receipt)
    return verdict


def _attempts_digest(context):
    path = _directory(context) / "operator-attempts.json"
    return digest(read_json(path)) if path.exists() else None


def validate_model_stop(context, result):
    """Recompute the verdict before normal delivery, including negative exhausted."""
    if result.get("status") not in NORMAL_STATUSES or not requires_model_loop(context):
        return
    directory = _directory(context)
    try:
        receipt = read_json(directory / "decision-receipt.json")
        if type(receipt.get("budget_exhausted")) is not bool:
            raise ContractError("model loop receipt requires a boolean budget state")
        ledger, history, remaining, fingerprints = _inputs(context)
        config, _ = _loop_config(context, history, fingerprints)
        verdict = _verdict(context, history, remaining, receipt.get("budget_exhausted") is True, config, fingerprints)
        expected = {"brief_sha256": digest(context.brief), "ledger_sha256": digest(ledger),
                    "history_sha256": digest(history), "evidence_sha256": fingerprints,
                    "evaluator_sha256": hashlib.sha256(EVALUATOR.read_bytes()).hexdigest(),
                    "candidates_remaining": remaining}
        expected.update(config_sha256=digest(config), attempts_sha256=_attempts_digest(context))
        if any(receipt.get(key) != value for key, value in expected.items()):
            raise ContractError("model loop stop receipt is stale or inputs/evidence changed")
        budget = context.remaining(allow_expired=True) <= RESERVE_SECONDS
        # A receipt issued before a new deadline/resume must not claim budget stop.
        if receipt.get("budget_exhausted") and not budget:
            raise ContractError("model loop budget stop no longer matches the actual deadline")
        if verdict != receipt.get("verdict") or verdict != read_json(directory / "decision.json"):
            raise ContractError("model loop stop verdict does not match replay")
        if verdict.get("action") != "stop":
            raise ContractError("model loop requires continue: execute directive and return to E/G")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise ContractError(f"normal model delivery requires workflow-evaluate stop: {exc}") from exc
