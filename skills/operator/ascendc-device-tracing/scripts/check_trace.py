#!/usr/bin/env python3
"""Check that an Ascend stage trace contains a clean capture of the requested stages."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys


def is_timestamp(value):
    return (type(value) is int or (isinstance(value, float) and math.isfinite(value))) and value >= 0


def check_trace(document, op, stages):
    if not isinstance(document, dict):
        raise ValueError("expected an Ascend stage trace object")

    metadata = document.get("otherData")
    if not isinstance(metadata, dict) or metadata.get("format") != "Ascend stage trace v1":
        raise ValueError("expected otherData.format to be Ascend stage trace v1")

    events = document.get("traceEvents")
    if not isinstance(events, list) or any(not isinstance(event, dict) for event in events):
        raise ValueError("traceEvents must be a list of event objects")

    issues = []
    if type(metadata.get("child_exit_code")) is not int or metadata["child_exit_code"] != 0:
        issues.append(f"workload exit code is {metadata.get('child_exit_code')!r}")
    diagnostics = metadata.get("diagnostics")
    if not isinstance(diagnostics, list):
        issues.append("otherData.diagnostics must be a list")
    else:
        issues.extend(f"collector diagnostic: {item}" for item in diagnostics)

    counts = Counter()
    total_intervals = 0
    for index, event in enumerate(events):
        if event.get("ph") != "X":
            continue
        total_intervals += 1
        args = event.get("args")
        name = event.get("name")
        if not isinstance(args, dict) or not isinstance(args.get("op"), str) or not isinstance(name, str):
            issues.append(f"traceEvents[{index}] has no valid stage or operator name")
            continue
        if not is_timestamp(event.get("ts")) or not is_timestamp(event.get("dur")):
            issues.append(f"traceEvents[{index}] has an invalid timestamp or duration")
            continue
        if op in args["op"]:
            counts[name] += 1

    if metadata.get("intervals") != total_intervals:
        issues.append("otherData.intervals disagrees with the number of complete events")
    if not counts:
        issues.append(f"no complete intervals match operator filter {op!r}")
    for name in stages:
        if name not in counts:
            issues.append(f"missing expected stage {name!r} for operator filter {op!r}")
    return counts, issues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--op", default="", help="operator entry-name substring")
    parser.add_argument("--stage", action="append", default=[], help="required exact stage name, repeatable")
    args = parser.parse_args()

    try:
        document = json.loads(args.trace.read_text(encoding="utf-8"))
        counts, issues = check_trace(document, args.op, args.stage)
    except (OSError, ValueError) as error:
        print(f"{args.trace}: {error}", file=sys.stderr)
        return 1

    for issue in issues:
        print(f"{args.trace}: {issue}", file=sys.stderr)
    if issues:
        return 1

    summary = ", ".join(f"{name}={count}" for name, count in sorted(counts.items()))
    print(f"{args.trace}: {sum(counts.values())} matching intervals ({summary})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
