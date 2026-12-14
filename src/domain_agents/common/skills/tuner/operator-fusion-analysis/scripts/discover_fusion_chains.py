"""Extract repeated small device-task chains; adjacency is not tensor dependency."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Iterator

VERSION = "ascend-timeline-v1"


def reject_constant(value):
    raise ValueError(f"non-finite JSON constant: {value}")


# Specific categories precede broad name fragments (e.g. QuantBatchMatmul).
CLASSIFIERS = (
    (
        "communication",
        r"hccl|hcom|all_?reduce|all_?gather|reduce_?scatter|alltoall|send|recv",
    ),
    ("sync", r"synchron|wait|barrier|recordevent|eventrecord|eventwait"),
    ("matmul", r"matmul|gemm|batchmatmul"),
    ("attention", r"attention|flashmla|gateddeltarule"),
    ("norm", r"rmsnorm|rms_norm|layernorm|layer_norm|l2norm"),
    ("activation", r"swiglu|silu|sigmoid|gelu|relu"),
    ("quant", r"dynamicquant|dynamic_quant|quantize|dequant"),
    ("rope", r"rope|rotary"),
    ("copy", r"copy|contiguous|concat|transpose|slice|\bcast\b"),
    ("add", r"\badd\b|^add_|_add$"),
    ("elementwise", r"\bmul\b|\bmuls\b|^mul_|_mul$|scale|affine|\bsub\b|\bdiv\b"),
)
BOUNDARIES = {"communication", "sync", "unknown", "matmul", "attention"}


def category(name: str, op_type: str = "") -> str:
    # Exported Type is preferred; core labels such as MIX_AIC are not op types.
    for value in (op_type, name):
        for result, pattern in CLASSIFIERS:
            if re.search(pattern, value, re.IGNORECASE):
                return result
    return "unknown"


def stable_id(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()[:16]


def number(value: Any) -> Decimal:
    result = Decimal(str(value))
    if not result.is_finite():
        raise ValueError("time must be finite")
    return result


class JSONStream:
    """Incremental JSON reader: retain one event, not a multi-GB trace string."""

    def __init__(self, handle):
        self.handle, self.buffer, self.pos, self.eof = handle, "", 0, False
        self.decoder = json.JSONDecoder(
            parse_float=Decimal, parse_constant=reject_constant
        )

    def peek(self):
        while True:
            while self.pos < len(self.buffer) and self.buffer[self.pos].isspace():
                self.pos += 1
            if self.pos < len(self.buffer):
                return self.buffer[self.pos]
            if self.eof:
                return ""
            chunk = self.handle.read(65536)
            self.buffer, self.pos = chunk, 0
            self.eof = not chunk

    def take(self, char):
        if self.peek() != char:
            raise ValueError(f"invalid/truncated trace: expected {char!r}")
        self.pos += 1

    def value(self):
        self.peek()
        while True:
            try:
                value, end = self.decoder.raw_decode(self.buffer, self.pos)
                # A number might end at a chunk boundary before its next digit.
                if end < len(self.buffer) or self.eof:
                    self.pos = end
                    return value
            except json.JSONDecodeError:
                if self.eof:
                    raise ValueError("invalid/truncated trace JSON") from None
            chunk = self.handle.read(65536)
            self.buffer, self.pos = self.buffer[self.pos :] + chunk, 0
            self.eof = not chunk

    def array(self):
        self.take("[")
        first = True
        while self.peek() != "]":
            if not first:
                self.take(",")
            yield self.value()
            first = False
        self.take("]")


def trace_events(path: Path) -> Iterator[tuple[int, dict]]:
    with path.open(encoding="utf-8-sig") as handle:
        stream = JSONStream(handle)
        if stream.peek() == "[":
            yield from enumerate(stream.array())
        else:
            stream.take("{")
            found, first = False, True
            while stream.peek() != "}":
                if not first:
                    stream.take(",")
                key = stream.value()
                if not isinstance(key, str):
                    raise ValueError("trace object keys must be strings")
                stream.take(":")
                if key == "traceEvents":
                    if found:
                        raise ValueError("duplicate traceEvents")
                    found = True
                    yield from enumerate(stream.array())
                else:
                    stream.value()
                first = False
            stream.take("}")
            if not found:
                raise ValueError("traceEvents missing")
        if stream.peek():
            raise ValueError("trailing trace data")


def _get(row, *keys):
    value = next((row[k] for k in keys if row.get(k) not in (None, "", "N/A")), None)
    # JSON traces sometimes export nested shape arrays, CSVs export strings.
    # Preserve the representation instead of losing dimensions or hashing lists.
    if isinstance(value, (list, dict)):
        return json.dumps(value, sort_keys=True, default=str, ensure_ascii=False)
    return value


def _event(row, target, ref, *, stream, start, duration, name, op_type=""):
    if not isinstance(name, str) or not name.strip():
        raise ValueError("missing task name")
    start, duration = number(start), number(duration)
    kind = category(name, op_type)
    if duration < 0 or (duration == 0 and kind != "sync"):
        raise ValueError("duration must be positive")
    return {
        "target": target["target"],
        "rank": str(target["rank"]),
        "device": str(target["device"]),
        "stream": None if stream is None else str(stream),
        "start": start,
        "duration": duration,
        "name": name,
        "op_type": op_type,
        "category": kind,
        "shape": _get(row, "Input Shapes", "Input Shape", "shape"),
        "dtype": _get(row, "Input Data Types", "Input Dtypes", "dtype"),
        "layout": _get(row, "Input Formats", "Input Format", "layout"),
        "model_id": _get(row, "Model Id", "Model ID", "Model_id"),
        "context_id": _get(row, "Context Id", "Context ID"),
        "step": _get(row, "Step Id", "Step ID"),
        "graph": _get(row, "Graph Id", "Graph ID"),
        "phase": target.get("phase"),
        "graph_mode": target.get("graph_mode"),
        "evidence_ref": ref,
        "task_id": _get(row, "Task Id", "Task ID"),
    }


def read_target(target: dict, path: Path, coverage: dict) -> list[dict]:
    events = []
    dropped = Counter()
    if target["format"] == "kernel_details.csv":
        with path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames or []
            for alternatives in [
                ("Name",),
                ("Start Time(us)",),
                ("Duration(us)",),
                ("Stream ID", "Stream Id", "Stream_id"),
            ]:
                if not set(alternatives) & set(fields):
                    raise ValueError(f"missing required CSV column {alternatives}")
            for line, row in enumerate(reader, 2):
                device = _get(row, "Device_id", "Device ID", "Device Id")
                if device is not None and str(device) != str(target["device"]):
                    dropped["other_device"] += 1
                    continue
                try:
                    events.append(
                        _event(
                            row,
                            target,
                            {"file": str(path), "line": line},
                            stream=_get(row, "Stream ID", "Stream Id", "Stream_id"),
                            start=row["Start Time(us)"],
                            duration=row["Duration(us)"],
                            name=row["Name"],
                            op_type=row.get("Type", ""),
                        )
                    )
                except (ValueError, InvalidOperation, TypeError):
                    # An unplaced task could sit between any two known tasks.
                    raise ValueError(
                        f"invalid task at CSV line {line}; adjacency unavailable"
                    ) from None
    elif target["format"] == "trace_view.json":
        hardware, streams = set(), {}
        # Metadata may appear after tasks: finish a streaming metadata pass first.
        for _, ev in trace_events(path):
            if not isinstance(ev, dict):
                raise ValueError("trace event must be an object")
            args = ev.get("args") or {}
            if ev.get("ph") == "M":
                if (
                    ev.get("name") == "process_name"
                    and args.get("name") == "Ascend Hardware"
                ):
                    hardware.add(ev.get("pid"))
                if ev.get("name") == "thread_name":
                    match = re.fullmatch(r"Stream\s+(\d+)", str(args.get("name", "")))
                    if match:
                        streams[(ev.get("pid"), ev.get("tid"))] = match[1]
        if len(hardware) != 1:
            raise ValueError("expected one Ascend Hardware process per target trace")
        for index, ev in trace_events(path):
            if ev.get("pid") not in hardware or ev.get("ph") not in {"X", "i", "I"}:
                continue
            args = ev.get("args") or {}
            stream = _get(args, "Physic Stream Id", "Stream Id", "Stream ID")
            if stream is None:
                stream = streams.get((ev.get("pid"), ev.get("tid")))
            try:
                events.append(
                    _event(
                        args,
                        target,
                        {"file": str(path), "event_index": index},
                        stream=stream,
                        start=ev.get("ts"),
                        duration=ev.get("dur", 0),
                        name=ev.get("name"),
                        op_type=args.get("Type", ""),
                    )
                )
            except (ValueError, InvalidOperation, TypeError):
                raise ValueError(
                    f"invalid hardware task at trace event {index}; adjacency unavailable"
                ) from None
    else:
        raise ValueError("unsupported format; DB requires a versioned adapter")
    coverage.update(
        events=len(events),
        dropped=dict(dropped),
        missing_stream_events=sum(e["stream"] is None for e in events),
        unknown_events=sum(e["category"] == "unknown" for e in events),
        missing_shape_events=sum(e["shape"] is None for e in events),
        source_size_bytes=path.stat().st_size,
    )
    if not events:
        raise ValueError(
            "no device tasks; this is not evidence of no fusion opportunities"
        )
    window = target.get("window_us")
    if window is not None:
        lo, hi = map(number, window)
        if lo >= hi:
            raise ValueError("window_us must have increasing bounds")
        events = [
            e
            for e in events
            if lo <= e["start"] and e["start"] + e["duration"] <= hi
            or e["stream"] is None and e["start"] <= hi and e["start"] + e["duration"] >= lo
        ]
        coverage["events_in_window"] = len(events)
    if not any(e["stream"] is not None for e in events):
        raise ValueError("no device tasks with known stream in selected scope")
    return events


def _identity(event):
    return tuple(event[k] for k in ("target", "rank", "device", "stream"))


def _context(event):
    return tuple(
        event[k]
        for k in ("model_id", "context_id", "step", "graph", "phase", "graph_mode")
    )


def _signature(event):
    # Exact names are intentional: no unverified erasure of tiling/dtype/dimensions.
    return tuple(
        event[k] for k in ("name", "op_type", "category", "shape", "dtype", "layout")
    )


def _signature_context(event):
    # Step IDs split adjacency, but repetitions across different steps belong
    # to the same candidate when model/graph/phase metadata agree.
    return tuple(
        event[k] for k in ("model_id", "context_id", "graph", "phase", "graph_mode")
    )


def discover(events, *, min_repeats=2, max_ops=6, max_hints=20, gap_us=100):
    queues, groups = defaultdict(list), {}
    unplaced = defaultdict(list)
    for e in events:
        identity = _identity(e)
        if e["stream"] is None:
            # The time is known, but the event could belong to any local stream.
            unplaced[identity[:3]].append(e)
        else:
            queues[identity].append(e)
    for identity, queue in sorted(queues.items()):
        queue.extend(unplaced.get(identity[:3], ()))
        queue.sort(key=lambda e: (e["start"], e["stream"] is not None))
        segment = []
        before = None

        def collect(after):
            for length in range(2, min(max_ops, len(segment)) + 1):
                for offset in range(len(segment) - length + 1):
                    span = segment[offset : offset + length]
                    key = (
                        identity,
                        _signature_context(span[0]),
                        tuple(_signature(e) for e in span),
                    )
                    item = groups.setdefault(
                        key,
                        {
                            "count": 0,
                            "total": Decimal(0),
                            "durations": [Decimal(0)] * length,
                            "minima": [None] * length,
                            "maxima": [None] * length,
                            "examples": [],
                        },
                    )
                    item["count"] += 1
                    item["total"] += sum(e["duration"] for e in span)
                    for i, e in enumerate(span):
                        item["durations"][i] += e["duration"]
                        item["minima"][i] = min(
                            item["minima"][i] or e["duration"], e["duration"]
                        )
                        item["maxima"][i] = max(
                            item["maxima"][i] or e["duration"], e["duration"]
                        )
                    if len(item["examples"]) < 3:
                        origin = queue[0]["start"]
                        item["examples"].append(
                            {
                                "events": [
                                    dict(
                                        evidence_ref=e["evidence_ref"],
                                        task_id=e["task_id"],
                                        name=e["name"],
                                        start_offset_us=str(e["start"] - origin),
                                        duration_us=str(e["duration"]),
                                        step=e["step"],
                                    )
                                    for e in span
                                ],
                                "queue_time_origin_us": str(origin),
                                "before": (segment[offset - 1] if offset else before),
                                "after": (
                                    segment[offset + length]
                                    if offset + length < len(segment)
                                    else after
                                ),
                            }
                        )

        previous = None
        # Track active overlap envelope: a short overlapping task must not hide
        # a long-running task and falsely reconnect a serial chain.
        busy_until = None
        for e in queue:
            boundary = e["stream"] is None or e["category"] in BOUNDARIES
            overlap = busy_until is not None and e["start"] < busy_until
            broken = previous is not None and (
                _context(e) != _context(previous)
                or overlap
                or e["start"] - (previous["start"] + previous["duration"])
                > number(gap_us)
            )
            if broken or boundary:
                collect(e)
                segment = []
                before = e if boundary else None
            if not boundary and not overlap:
                segment.append(e)
            busy_until = max(busy_until or e["start"], e["start"] + e["duration"])
            previous = e
        collect(None)
    hints = []
    for key, data in groups.items():
        if data["count"] < min_repeats:
            continue
        identity, context, signature = key
        hint = {
            "id": "timeline-" + stable_id(key),
            "discovery_sources": ["timeline"],
            "queue": dict(zip(("target", "rank", "device", "stream"), identity)),
            "context": dict(
                zip(("model_id", "context_id", "graph", "phase", "graph_mode"), context)
            ),
            "operators": [
                dict(
                    zip(("name", "op_type", "category", "shape", "dtype", "layout"), s)
                )
                for s in signature
            ],
            "occurrences": data["count"],
            "total_device_duration_us": float(data["total"]),
            "operator_total_duration_us": list(map(float, data["durations"])),
            "operator_duration_stats_us": [
                {
                    "min": float(lo),
                    "max": float(hi),
                    "mean": float(total / data["count"]),
                }
                for lo, hi, total in zip(
                    data["minima"], data["maxima"], data["durations"]
                )
            ],
            "dependency_status": "unconfirmed",
            "examples": [],
            "unknowns": [
                "tensor dependencies",
                "external consumers",
                "source mapping",
                "bound",
                "benefit",
            ],
        }
        if any(x is None for s in signature for x in s[3:]) or any(
            x is None for x in context
        ):
            hint["classification_confidence"] = "partial-metadata"
        else:
            hint["classification_confidence"] = "classified"
        for example in data["examples"]:
            converted = {
                "events": example["events"],
                "queue_time_origin_us": example["queue_time_origin_us"],
            }
            for side in ("before", "after"):
                e = example[side]
                converted[side] = (
                    {
                        "name": e["name"],
                        "category": e["category"],
                        "evidence_ref": e["evidence_ref"],
                    }
                    if e
                    else None
                )
            hint["examples"].append(converted)
        hints.append(hint)
    hints.sort(
        key=lambda h: (
            -h["total_device_duration_us"],
            -h["occurrences"],
            -len(h["operators"]),
            h["id"],
        )
    )
    hints = hints[:max_hints]
    # Preserve subchains and mark sampled containment. Never sum overlapping hints.
    for hint in hints:
        refs = {
            tuple(json.dumps(e["evidence_ref"], sort_keys=True) for e in ex["events"])
            for ex in hint["examples"]
        }
        hint["sampled_contained_in"] = [
            other["id"]
            for other in hints
            if other is not hint
            and any(
                any(
                    tuple(
                        json.dumps(e["evidence_ref"], sort_keys=True)
                        for e in ex["events"]
                    )[i : i + len(r)]
                    == r
                    for i in range(len(ex["events"]) - len(r) + 1)
                )
                for r in refs
                for ex in other["examples"]
            )
            and len(other["operators"]) > len(hint["operators"])
        ]
    return hints


def load_events(manifest, base):
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be an object")
    coverage, events, seen = [], [], set()
    targets = manifest.get("targets", [])
    if not isinstance(targets, list):
        raise ValueError("targets must be a list")
    for target in targets:
        if not isinstance(target, dict):
            raise ValueError("targets entries must be objects")
        for field in ("target", "rank", "device", "format", "path"):
            if field not in target or target[field] in (None, ""):
                raise ValueError(f"target requires explicit {field}")
        if not isinstance(target["target"], str) or not isinstance(target["path"], str):
            raise ValueError("target and path must be strings")
        if any(type(target[k]) not in (int, str) for k in ("rank", "device")):
            raise ValueError(
                "rank/device must be explicit string or integer identities"
            )
        path = (base / target["path"]).resolve()
        identity = (target["target"], str(target["rank"]), str(target["device"]))
        record = {"target": identity, "file": str(path), "format": target["format"]}
        # One source per target/rank/device: reject duplicate CSV/trace counting.
        if identity in seen:
            raise ValueError(
                "choose one task source per target/rank/device; do not merge CSV and trace"
            )
        seen.add(identity)
        try:
            batch = read_target(target, path, record)
            record["status"] = "available"
            events.extend(batch)
        except (ValueError, OSError, csv.Error) as exc:
            record.update(status="unavailable", reason=str(exc))
        coverage.append(record)
    return events, coverage


def validate_parameters(min_repeats, max_ops, max_hints, gap_us):
    if any(type(v) is not int for v in (min_repeats, max_ops, max_hints)) or isinstance(
        gap_us, bool
    ):
        raise ValueError("discovery counts must be integers and gap_us numeric")
    if (
        min_repeats < 2
        or not 2 <= max_ops <= 12
        or not 1 <= max_hints <= 200
        or number(gap_us) < 0
    ):
        raise ValueError(
            "require repeats>=2, 2<=max_ops<=12, 1<=max_hints<=200, gap_us>=0"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-repeats", type=int, default=2)
    parser.add_argument("--max-ops", type=int, default=6)
    parser.add_argument("--max-hints", type=int, default=20)
    parser.add_argument("--gap-us", type=float, default=100)
    args = parser.parse_args()
    try:
        validate_parameters(args.min_repeats, args.max_ops, args.max_hints, args.gap_us)
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        events, coverage = load_events(manifest, args.manifest.parent)
        hints = discover(
            events,
            min_repeats=args.min_repeats,
            max_ops=args.max_ops,
            max_hints=args.max_hints,
            gap_us=args.gap_us,
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "fusion_hints.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "parser_version": VERSION,
                    "manifest": manifest,
                    "parameters": {
                        k: getattr(args, k)
                        for k in ("min_repeats", "max_ops", "max_hints", "gap_us")
                    },
                    "coverage": coverage,
                    "hints": hints,
                    "limitations": [
                        "adjacency does not prove dependency",
                        "overlapping hint durations must not be summed",
                    ],
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
