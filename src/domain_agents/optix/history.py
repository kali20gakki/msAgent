"""Rebuild the within-run method history from archived trial evidence."""

import json
import logging
import math
import posixpath
from pathlib import Path, PurePosixPath
from statistics import median

from domain_agents.common.model_service.manager import save

HISTORY_NAME = "method-history.json"
log = logging.getLogger(__name__)


def _reject_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


def _read(path):
    if not path.is_file() or path.is_symlink():
        return None
    value = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)
    if not isinstance(value, dict):
        raise ValueError(f"Invalid tuning history source: {path}")
    return value


def _read_source(path, errors):
    try:
        return _read(path)
    except (OSError, ValueError, TypeError) as exc:
        errors[path.name] = str(exc)
        return None


def _card_id(card, knowledge_root):
    path = PurePosixPath(posixpath.normpath(card.replace("\\", "/")))
    for root in (knowledge_root or {}).values():
        root = PurePosixPath(posixpath.normpath(root.replace("\\", "/")))
        if path.is_relative_to(root):
            return path.relative_to(root).as_posix()
    return path.as_posix()


def _trial_entry(folder, knowledge_root):
    errors = {}
    candidate = _read_source(folder / "candidate.json", errors)
    trial = _read_source(folder / "trial.json", errors)
    if candidate is None and trial is None and not errors:
        return None
    candidate = candidate or {}
    trial = trial or {}
    observation = _read_source(folder / "observability/summary.json", errors)
    observation_ref = (f"trials/{folder.name}/observability/summary.json"
                       if observation and observation.get("targets") else None)
    cards = candidate.get("method_cards") or []
    if not isinstance(cards, list):
        cards = []
    cards = list(dict.fromkeys(_card_id(card, knowledge_root) for card in cards
                               if isinstance(card, str) and card.strip()))
    return {
        "id": folder.name,
        "phase": trial.get("phase", candidate.get("phase")),
        "status": trial.get("status", "unreadable" if "trial.json" in errors else "unrecorded"),
        "started": trial.get("started"),
        "cleanup": trial.get("cleanup"),
        "concurrency": trial.get("concurrency", candidate.get("concurrency")),
        "changes": trial.get("changes", candidate.get("changes")),
        "reason": candidate.get("reason"),
        "method_cards": cards,
        "source_id": trial.get("source_id", candidate.get("source_id")),
        "metrics": trial.get("metrics"),
        "meets_slo": trial.get("meets_slo"),
        "error": trial.get("error"),
        "observation_ref": observation_ref,
        "observation_status": trial.get("observation_status") or (
            {"status": observation.get("status"), "reason": "no targets" if not observation_ref else None}
            if observation else None),
        "source_errors": errors,
        "candidate_ref": f"trials/{folder.name}/candidate.json" if candidate else None,
        "trial_ref": f"trials/{folder.name}/trial.json" if trial else None,
    }


def _measured(entry):
    return entry["status"] == "measured" and entry["cleanup"] == "stopped"


def _throughput(entry):
    metrics = entry.get("metrics")
    value = metrics.get("throughput_median") if isinstance(metrics, dict) else None
    return value if type(value) in (int, float) and math.isfinite(value) and value > 0 else None


def _build_history(output, knowledge_root):
    entries = []
    for folder in sorted(output.iterdir()):
        if folder.is_dir() and not folder.is_symlink():
            entry = _trial_entry(folder, knowledge_root)
            if entry is not None:
                entries.append(entry)

    baselines = [entry for entry in entries if entry["phase"] == "baseline" and _measured(entry)]
    baseline_speeds = [speed for entry in baselines if (speed := _throughput(entry)) is not None]
    baseline_speed = median(baseline_speeds) if baseline_speeds else None
    baseline_loads = [entry["concurrency"] for entry in baselines]
    methods = {}
    for entry in entries:
        if entry["phase"] != "search":
            continue
        if _measured(entry) and baseline_speed and entry["metrics"]:
            speed = _throughput(entry)
            if speed is not None:
                entry["throughput_gain_vs_baseline_pct"] = (speed / baseline_speed - 1) * 100
                entry["same_concurrency_as_baseline"] = all(load == entry["concurrency"] for load in baseline_loads)
        for card in entry["method_cards"]:
            methods.setdefault(card, []).append(entry["id"])

    document = {
        "schema_version": 1,
        "baseline_trials": [entry["id"] for entry in baselines],
        "methods": methods,
        "trials": entries,
    }
    return document


def refresh_history(output, *, knowledge_root=None):
    """Publish a best-effort derived index, without masking trial or resume errors."""
    output = Path(output)
    try:
        document = _build_history(output, knowledge_root)
        save(output / HISTORY_NAME, document)
        return document
    except Exception as exc:
        log.warning("Unable to refresh derived OptiX method history: %s", exc)
        return None
