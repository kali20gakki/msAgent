"""Combine pattern, timeline and selected-hotspot leads without claiming fusibility."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from discover_fusion_chains import (
    VERSION,
    discover,
    load_events,
    stable_id,
    validate_parameters,
)


def _source_files(manifest, base):
    result, coverage = [], []
    entries = manifest.get("source_files", [])
    if not isinstance(entries, list):
        raise ValueError("source_files must be a list")
    seen = set()
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise ValueError("source_files entries require path string")
        path = (base / entry["path"]).resolve()
        if path in seen:
            continue
        seen.add(path)
        try:
            # Explicit files only; never recursively scan private envs/credentials.
            if path.suffix not in {".py", ".cpp", ".cc", ".h", ".hpp", ".c", ".cu"}:
                raise ValueError("not a supported source file")
            lines = path.read_text(encoding="utf-8-sig").splitlines()
            result.append((path, entry, lines))
            coverage.append(
                {
                    "file": str(path),
                    "status": "available",
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
        except (OSError, ValueError) as exc:
            coverage.append(
                {"file": str(path), "status": "unavailable", "reason": str(exc)}
            )
    return result, coverage


def pattern_hints(events, files, rules):
    # Separate per-target/rank/device denominators, never add ranks together.
    duration = Counter()
    totals = Counter()
    for event in events:
        queue_target = (event["target"], event["rank"], event["device"])
        duration[(queue_target, event["category"])] += event["duration"]
        totals[queue_target] += event["duration"]
    hints, decisions = [], []
    for rule in rules["patterns"]:
        profiles = []
        for identity in sorted(totals):
            amounts = {
                cat: float(duration[(identity, cat)]) for cat in rule["categories"]
            }
            if any(amounts.values()):
                profiles.append(
                    {
                        "target": identity,
                        "category_device_duration_us": amounts,
                        "denominator_device_duration_us": float(totals[identity]),
                        "note": "task duration sum; not critical-path or utilization",
                    }
                )
        matches = []
        for path, entry, lines in files:
            anchors = []
            for alternatives in rule["source_anchor_groups"]:
                hits = [
                    {"file": str(path), "line": i, "anchor": term}
                    for i, line in enumerate(lines, 1)
                    for term in alternatives
                    if term.lower() in line.lower()
                ]
                anchors.append(hits[:12])
            if not all(anchors):
                continue
            markers = [
                {"file": str(path), "line": i, "marker": term}
                for i, line in enumerate(lines, 1)
                for term in rule["existing_markers"]
                if term.lower() in line.lower()
            ]
            matches.append(
                {
                    "file": str(path),
                    "source_context": entry.get("context"),
                    "anchors": anchors,
                    "existing_fusion_markers": markers[:12],
                }
            )
        decisions.append(
            {
                "pattern_id": rule["id"],
                "profile_category_signal": bool(profiles),
                "source_matches": len(matches),
                "status": "hint" if matches else "no-source-match",
                "reason": (
                    "keywords only; inspect executed branch"
                    if matches
                    else "no supplied file contains all anchor groups"
                ),
            }
        )
        for match in matches:
            hints.append(
                {
                    "id": "pattern-" + stable_id([rule["id"], match]),
                    "discovery_sources": ["pattern"],
                    "pattern_id": rule["id"],
                    "pattern_reference": rule["reference"],
                    "source_evidence": match,
                    "profile_signals": profiles,
                    "dependency_status": "unconfirmed",
                    "unknowns": [
                        "actual operation instances",
                        "executed branch",
                        "tensor dependencies",
                        "existing fusion dispatch",
                        "benefit",
                    ],
                    "note": "file-level anchors are search leads, not a matched tensor chain",
                }
            )
    return hints, decisions


def hotspot_hints(manifest):
    result = []
    items = manifest.get("selected_hotspots", [])
    if not isinstance(items, list):
        raise ValueError("selected_hotspots must be a list")
    seen = set()
    for item in items:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("id"), str)
            or not item["id"].strip()
        ):
            raise ValueError("selected_hotspots entries require nonempty id")
        refs = item.get("evidence_refs", [])
        if item["id"] in seen:
            raise ValueError("duplicate selected hotspot id")
        seen.add(item["id"])
        if not isinstance(refs, list) or any(
            not isinstance(r, str) or not r.strip() for r in refs
        ):
            raise ValueError("hotspot evidence_refs must be a list of nonempty strings")
        result.append(
            {
                "id": "hotspot-" + stable_id(item),
                "discovery_sources": ["hotspot"],
                "hotspot_id": item["id"],
                "selection": item,
                "dependency_status": "unconfirmed",
                "unknowns": [
                    "producer and all consumers",
                    "alias/inplace state",
                    "stream synchronization",
                    "benefit",
                ],
                "next_action": "hotspot-op-attribution maps actual loaded source; operator-fusion-analysis traces variables",
            }
        )
    return result


def confirmed_boundaries(path):
    """Merge only caller-confirmed identical operations AND replacement boundary."""
    if path is None:
        return []
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError("confirmed_boundaries must be a JSON list")
    for item in records:
        if not isinstance(item, dict) or set(item) != {
            "hint_ids",
            "operation_instances",
            "boundary",
            "evidence_refs",
        }:
            raise ValueError(
                "boundary requires hint_ids, operation_instances, boundary, evidence_refs"
            )
        for field in item:
            values = item[field]
            if (
                not isinstance(values, list)
                or not values
                or any(not isinstance(v, str) or not v.strip() for v in values)
            ):
                raise ValueError(f"boundary.{field} must be a nonempty string list")
            if len(values) != len(set(values)):
                raise ValueError(f"boundary.{field} contains duplicates")
        if len(item["operation_instances"]) < 2:
            raise ValueError(
                "boundary requires at least two distinct operation instances"
            )
    return records


def merge_hints(hints, records):
    by_id = {h["id"]: h for h in hints}
    used, candidates = set(), []
    for record in records:
        ids = record["hint_ids"]
        if set(ids) - by_id.keys() or used.intersection(ids):
            raise ValueError("unknown or already merged hint ID")
        used.update(ids)
        candidates.append(
            {
                "id": "candidate-" + stable_id(record),
                "hint_ids": ids,
                "discovery_sources": sorted(
                    {s for i in ids for s in by_id[i]["discovery_sources"]}
                ),
                "operation_instances": record["operation_instances"],
                "boundary": record["boundary"],
                "evidence_refs": record["evidence_refs"],
                "dependency_status": "unconfirmed",
                "next_action": "source-evidence.md -> chain.json -> fusion_candidate.py -> development-brief.md",
            }
        )
    # Unconfirmed hints stay separate even when their names look similar.
    return candidates, [h["id"] for h in hints if h["id"] not in used]


def run(manifest, base, *, boundaries=None):
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be an object")
    params = {"min_repeats": 2, "max_ops": 6, "max_hints": 20, "gap_us": 100}
    supplied = manifest.get("parameters", {})
    if not isinstance(supplied, dict) or supplied.keys() - params.keys():
        raise ValueError("unknown discovery parameters")
    params.update(supplied)
    for key in ("min_repeats", "max_ops", "max_hints"):
        if type(params[key]) is not int:
            raise ValueError(f"{key} must be integer")
    validate_parameters(**params)
    events, coverage = load_events(manifest, base)
    files, source_coverage = _source_files(manifest, base)
    rules = json.loads(
        (Path(__file__).parents[1] / "assets/discovery-patterns.json").read_text(
            encoding="utf-8"
        )
    )
    patterns, decisions = pattern_hints(events, files, rules)
    timeline = discover(events, **params)
    hotspots = hotspot_hints(manifest)
    hints = patterns + timeline + hotspots
    candidates, unmerged = merge_hints(hints, boundaries or [])
    return {
        "schema_version": 1,
        "parser_version": VERSION,
        "pattern_rule_version": rules["version"],
        "manifest": manifest,
        "parameters": params,
        "coverage": {"profile": coverage, "source": source_coverage},
        "routes": {
            "pattern": {
                "status": "available" if files else "unavailable",
                "decisions": decisions,
            },
            "timeline": {
                "status": "available" if events else "unavailable",
                "hint_count": len(timeline),
            },
            "hotspot": {
                "status": "available" if hotspots else "not-supplied",
                "hint_count": len(hotspots),
            },
        },
        "hints": hints,
        "candidates": candidates,
        "unmerged_hint_ids": unmerged,
        "limitations": [
            "no route automatically proves dependencies, bound or profitability",
            "same name/shape is not sufficient to merge candidates",
            "do not sum overlapping hints or ranks as a request critical path",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--confirmed-boundaries", type=Path)
    args = parser.parse_args()
    try:
        result = run(
            json.loads(args.manifest.read_text(encoding="utf-8")),
            args.manifest.parent,
            boundaries=confirmed_boundaries(args.confirmed_boundaries),
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "fusion_hints.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        summary = ["# Fusion discovery", "", "All results are unconfirmed leads.", ""]
        summary.extend(
            f"- {name}: {data['status']}" for name, data in result["routes"].items()
        )
        for records in result["coverage"].values():
            for record in records:
                if record["status"] == "unavailable":
                    summary.append(
                        f"- Unavailable {record['file']}: {record['reason']}"
                    )
        summary.extend(
            [
                "",
                "| Hint | Source | Operations / pattern / hotspot |",
                "| --- | --- | --- |",
            ]
        )
        for hint in result["hints"]:
            name = (
                hint.get("pattern_id")
                or hint.get("hotspot_id")
                or " → ".join(o["name"] for o in hint["operators"])
            )
            summary.append(
                f"| {hint['id']} | {','.join(hint['discovery_sources'])} | {name.replace('|', '/')} |"
            )
        (args.output_dir / "summary.md").write_text(
            "\n".join(summary) + "\n", encoding="utf-8"
        )
    except (ValueError, OSError, TypeError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
