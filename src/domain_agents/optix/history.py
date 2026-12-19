"""Rebuild the within-run method history from archived trial evidence."""

import json
import os
from pathlib import Path, PurePosixPath
from statistics import median

from domain_agents.common.model_service.manager import save

HISTORY_NAME = "method-history.json"


def _read(path):
    if not path.is_file() or path.is_symlink():
        return None
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Invalid tuning history source: {path}")
    return value


def _card_id(card, knowledge_root):
    path = PurePosixPath(card.replace("\\", "/"))
    if knowledge_root is not None and path.is_absolute() and path.is_relative_to(knowledge_root):
        path = path.relative_to(knowledge_root)
    return path.as_posix()


def _trial_entry(folder, knowledge_root):
    candidate = _read(folder / "candidate.json")
    trial = _read(folder / "trial.json")
    if candidate is None and trial is None:
        return None
    candidate = candidate or {}
    trial = trial or {}
    cards = candidate.get("method_cards") or []
    if not isinstance(cards, list):
        cards = []
    cards = list(dict.fromkeys(_card_id(card, knowledge_root) for card in cards
                               if isinstance(card, str) and card.strip()))
    return {
        "id": folder.name,
        "phase": trial.get("phase", candidate.get("phase")),
        "status": trial.get("status", "unrecorded"),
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
        "observation_ref": f"trials/{folder.name}/observability/summary.json"
        if (folder / "observability/summary.json").is_file() else None,
        "candidate_ref": f"trials/{folder.name}/candidate.json" if candidate else None,
        "trial_ref": f"trials/{folder.name}/trial.json" if trial else None,
    }


def _measured(entry):
    return entry["status"] == "measured" and entry["cleanup"] == "stopped"


def refresh_history(output):
    """Atomically publish a derived index; trial artifacts remain authoritative."""
    output = Path(output)
    raw_root = os.environ.get("TUNER_OPTIX_KNOWLEDGE")
    knowledge_root = PurePosixPath(raw_root.replace("\\", "/")) if raw_root else None
    entries = []
    for folder in sorted(output.iterdir()):
        if folder.is_dir() and not folder.is_symlink():
            entry = _trial_entry(folder, knowledge_root)
            if entry is not None:
                entries.append(entry)

    baselines = [entry for entry in entries if entry["phase"] == "baseline" and _measured(entry)]
    baseline_speeds = [entry["metrics"]["throughput_median"] for entry in baselines
                       if entry["metrics"] and entry["metrics"].get("throughput_median") is not None]
    baseline_speed = median(baseline_speeds) if baseline_speeds else None
    baseline_loads = {entry["concurrency"] for entry in baselines}
    methods = {}
    for entry in entries:
        if entry["phase"] != "search":
            continue
        if _measured(entry) and baseline_speed and entry["metrics"]:
            speed = entry["metrics"].get("throughput_median")
            if speed is not None:
                entry["throughput_gain_vs_baseline_pct"] = (speed / baseline_speed - 1) * 100
                entry["same_concurrency_as_baseline"] = baseline_loads == {entry["concurrency"]}
        for card in entry["method_cards"]:
            methods.setdefault(card, []).append(entry["id"])

    document = {
        "schema_version": 1,
        "baseline_trials": [entry["id"] for entry in baselines],
        "methods": methods,
        "trials": entries,
    }
    save(output / HISTORY_NAME, document)
    return document
