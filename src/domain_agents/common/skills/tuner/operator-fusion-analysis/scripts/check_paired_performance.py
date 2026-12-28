"""Validate comparable fusion timings; does not prove the measurement contents."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median


def check(spec, evidence_root):
    if not isinstance(spec, dict) or spec.get("schema_version") != 1 or not isinstance(spec.get("candidate_id"), str) or not spec["candidate_id"]:
        raise ValueError("paired performance requires schema_version=1 and candidate_id")
    fields = ("hardware", "software", "shape", "dtype", "stride", "graph_mode",
              "timing_method", "scope", "warmup", "repeats", "allocation", "synchronization")
    root = Path(evidence_root).resolve()
    sides = []
    for name in ("baseline", "candidate"):
        side = spec.get(name, {})
        if not isinstance(side, dict):
            raise ValueError(f"{name} must be an object")
        protocol = side.get("protocol", {})
        if not isinstance(protocol, dict):
            raise ValueError(f"{name} protocol must be an object")
        if any(key not in protocol or protocol[key] is None or protocol[key] == "" for key in fields):
            raise ValueError(f"{name} protocol is incomplete")
        for key in ("warmup", "repeats"):
            if type(protocol[key]) is not int or protocol[key] < 1:
                raise ValueError(f"{name} requires positive {key}")
        if not isinstance(side.get("implementation"), str) or not side["implementation"]:
            raise ValueError(f"{name} requires implementation fingerprint")
        samples = side.get("samples_us")
        if (not isinstance(samples, list) or len(samples) < 2 or any(
                type(value) not in (int, float) or not math.isfinite(value) or value <= 0 for value in samples)):
            raise ValueError(f"{name} requires at least two positive finite samples_us")
        refs = side.get("evidence_refs")
        if not isinstance(refs, list) or not refs:
            raise ValueError(f"{name} requires raw evidence_refs")
        fingerprints = {}
        for ref in refs:
            if not isinstance(ref, str) or not ref or Path(ref).is_absolute():
                raise ValueError("paired evidence paths must be relative to evidence root")
            path = (root / ref).resolve()
            if not path.is_relative_to(root) or not path.is_file() or not path.stat().st_size:
                raise ValueError(f"missing or invalid paired evidence: {ref}")
            fingerprints[ref] = hashlib.sha256(path.read_bytes()).hexdigest()
        sides.append((protocol, samples, fingerprints))
    if sides[0][0] != sides[1][0]:
        raise ValueError("baseline/candidate protocols differ; do not compare profiler, eager or graph timings")
    if len(sides[0][1]) != len(sides[1][1]):
        raise ValueError("baseline/candidate sample counts differ")
    before, after = (median(side[1]) for side in sides)
    return {"candidate_id": spec["candidate_id"], "baseline_us": before,
            "candidate_us": after, "saving_us": before - after,
            "speedup": before / after,
            "evidence_files": {name: side[2] for name, side in zip(("baseline", "candidate"), sides)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--evidence-root", type=Path)
    args = parser.parse_args()
    result = check(json.loads(args.input.read_text()), args.evidence_root or args.input.parent)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
