#!/usr/bin/env python3
"""Summarize PipeTimeline trace.json manual intervals vs real pipe busy time.

Usage:
    python3 analyze_pipe_trace.py trace.json
    python3 analyze_pipe_trace.py trace.json --json report.json
"""
import argparse
import json
import statistics
import sys
from collections import defaultdict

PIPE_NAMES = {"CUBE", "FIXP", "FLOAT", "VECTOR", "SCALAR", "MTE1", "MTE2", "MTE3"}


def load_events(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    events = data.get("traceEvents", [])
    return [e for e in events if e.get("ph") == "X" and "ts" in e and "dur" in e]


def is_manual_interval(e):
    name = str(e.get("name", ""))
    if name in PIPE_NAMES:
        return False
    if name.startswith("MarkStamp"):
        return False
    if name.startswith("Region"):
        return False
    if float(e.get("dur", 0)) <= 0:
        return False
    return True


def overlap(a_start, a_end, b_start, b_end):
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", help="msopprof trace.json")
    parser.add_argument("--json", help="write machine-readable report")
    parser.add_argument("--include-scalar", action="store_true",
                        help="also analyze SCALAR mirrored intervals")
    args = parser.parse_args()

    events = load_events(args.trace)
    active_by_pid_tid = defaultdict(list)
    for e in events:
        name = str(e.get("name", ""))
        if name == e.get("tid") and e.get("tid") in PIPE_NAMES:
            active_by_pid_tid[(e.get("pid"), e.get("tid"))].append(e)

    stats = defaultdict(lambda: {"dur": [], "busy": [], "ratio": [], "ids": set()})
    details = []
    for e in events:
        if not is_manual_interval(e):
            continue
        tid = e.get("tid")
        if tid == "SCALAR" and not args.include_scalar:
            continue
        pid = e.get("pid")
        start = float(e["ts"])
        end = start + float(e["dur"])
        busy = 0.0
        for a in active_by_pid_tid.get((pid, tid), []):
            busy += overlap(start, end, float(a["ts"]), float(a["ts"]) + float(a["dur"]))
        dur = float(e["dur"])
        ratio = busy / dur if dur > 0 else 0.0
        key = (str(e.get("name")), str(tid))
        s = stats[key]
        s["dur"].append(dur)
        s["busy"].append(busy)
        s["ratio"].append(ratio)
        s["ids"].add(pid)
        details.append({
            "name": str(e.get("name")),
            "pipe": str(tid),
            "pid": pid,
            "ts": start,
            "dur": dur,
            "pipe_busy": busy,
            "busy_ratio": ratio,
        })

    rows = []
    for (name, tid), s in sorted(stats.items()):
        rows.append({
            "name": name,
            "pipe": tid,
            "count": len(s["dur"]),
            "min_us": min(s["dur"]),
            "avg_us": statistics.mean(s["dur"]),
            "max_us": max(s["dur"]),
            "avg_pipe_busy_us": statistics.mean(s["busy"]),
            "avg_busy_ratio": statistics.mean(s["ratio"]),
            "cores": len(s["ids"]),
        })

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"summary": rows, "details": details}, f, ensure_ascii=False, indent=2)

    print(f"trace: {args.trace}")
    print(f"manual intervals: {len(details)}")
    print("")
    header = f"{'name':28s} {'pipe':7s} {'count':>5s} {'min':>8s} {'avg':>8s} {'max':>8s} {'busy':>8s} {'ratio':>7s}"
    print(header)
    print("-" * len(header))
    for r in rows:
        print(f"{r['name'][:28]:28s} {r['pipe']:7s} {r['count']:5d} "
              f"{r['min_us']:8.4f} {r['avg_us']:8.4f} {r['max_us']:8.4f} "
              f"{r['avg_pipe_busy_us']:8.4f} {r['avg_busy_ratio']*100:6.1f}%")
    if not details:
        print("No non-SCALAR manual intervals found. Check --include-scalar or the trace mapping.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
