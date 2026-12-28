"""Discovery must preserve queue/context boundaries and never infer dependencies."""

import csv
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

SKILL = Path(__file__).parents[3] / "src/domain_agents/common/skills/tuner/operator-fusion-analysis"
SCRIPTS = SKILL / "scripts"


def module(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


timeline = module("discover_fusion_chains")
combined = module("discover_fusion_candidates")


def event(name, t, *, rank=0, stream=1, shape="8,128", step=None, duration=1):
    return timeline._event(
        {"shape": shape, "dtype": "BF16", "layout": "ND", "Step Id": step},
        {
            "target": "host/container",
            "rank": rank,
            "device": rank,
            "phase": "decode",
            "graph_mode": "full",
        },
        {"file": "trace.json", "event_index": f"{rank}-{stream}-{t}"},
        stream=stream,
        start=t,
        duration=duration,
        name=name,
    )


def test_same_chain_repeated_across_steps_preserves_queue():
    events = []
    for rank in (0, 1):
        for step in (1, 2):
            events += [
                event("MatMul", step * 10, rank=rank, step=step),
                event("SwiGlu", step * 10 + 2, rank=rank, step=step),
                event("DynamicQuant", step * 10 + 4, rank=rank, step=step),
            ]
    hints = timeline.discover(events)
    assert len(hints) == 2
    assert all(h["occurrences"] == 2 for h in hints)
    assert all(h["dependency_status"] == "unconfirmed" for h in hints)
    assert {h["queue"]["rank"] for h in hints} == {"0", "1"}
    assert hints[0]["examples"][0]["before"]["name"] == "MatMul"


@pytest.mark.parametrize("barrier", ["hcom_allReduce", "StreamSynchronize", "UnknownKernel", "MatMul"])
def test_never_stitches_over_non_small_task(barrier):
    events = [event("SwiGlu", 0), event(barrier, 2), event("DynamicQuant", 4)]
    # Repeat the same three-task fragment twice; still no small serial chain.
    assert timeline.discover(events + [dict(e, start=e["start"] + 10) for e in events]) == []


def test_barrier_fixture_uses_explicit_time():
    # Avoid hidden non-local fixture state.
    assert timeline.category("QuantBatchMatmulV3") == "matmul"
    assert timeline.category("MatmulAllReduce") == "communication"


def test_csv_missing_stream_splits_every_local_queue(tmp_path):
    path = tmp_path / "kernel_details.csv"
    path.write_text(
        "Name,Start Time(us),Duration(us),Stream ID\n"
        "SwiGlu,0,1,1\nDynamicQuant,3,1,1\n"
        "SwiGlu,0,1,2\nDynamicQuant,3,1,2\n"
        "hcom_allReduce,2\t,1,N/A\n"
        "SwiGlu,10,1,1\nDynamicQuant,12,1,1\n"
        "MatMul,15,1,1\n"
        "SwiGlu,20,1,1\nDynamicQuant,22,1,1\n",
        encoding="utf-8",
    )
    target = {"target": "host", "rank": 0, "device": 0, "format": "kernel_details.csv", "path": str(path)}
    events, coverage = timeline.load_events({"targets": [target]}, tmp_path)
    assert coverage[0]["missing_stream_events"] == 1
    hints = timeline.discover(events)
    assert [(h["queue"]["stream"], h["occurrences"]) for h in hints] == [("1", 2)]


@pytest.mark.parametrize("change", ["stream", "shape", "step", "gap", "overlap", "long_overlap"])
def test_no_false_repeat_across_boundaries(change):
    a, b = event("SwiGlu", 0), event("DynamicQuant", 2)
    if change == "stream":
        b["stream"] = "2"
    elif change == "shape":
        # Different shapes must not be aggregated into the same signature.
        return_value = timeline.discover([a, b, event("SwiGlu", 10, shape="9,128"), event("DynamicQuant", 12)])
        assert return_value == []
        return
    elif change == "step":
        a["step"], b["step"] = 1, 2
    elif change == "gap":
        b["start"] = timeline.number(1000)
    elif change == "overlap":
        a["duration"] = timeline.number(5)
    else:
        # Long outer task spans both small inner tasks.
        outer = event("UnknownKernel", -1, duration=10)
        assert (
            timeline.discover(
                [
                    outer,
                    a,
                    b,
                    dict(outer, start=timeline.number(20)),
                    event("SwiGlu", 21),
                    event("DynamicQuant", 23),
                ]
            )
            == []
        )
        return
    assert timeline.discover([a, b, dict(a, start=a["start"] + 2000), dict(b, start=b["start"] + 2000)]) == []


def test_large_timestamp_precision():
    t = "1795854299889978.673"
    a = event("SwiGlu", t, duration="0.001")
    b = event("DynamicQuant", "1795854299889978.675", duration="0.001")
    hints = timeline.discover([a, b, dict(a, start=a["start"] + 1), dict(b, start=b["start"] + 1)])
    assert hints[0]["examples"][0]["events"][1]["start_offset_us"] == "0.002"


def trace(path, *, array=False, broken=False, cpu_only=False):
    hardware = "Python" if cpu_only else "Ascend Hardware"
    events = [
        {"ph": "M", "name": "process_name", "pid": 9, "args": {"name": hardware}},
        {
            "ph": "M",
            "name": "thread_name",
            "pid": 9,
            "tid": 3,
            "args": {"name": "Stream 3"},
        },
    ]
    for t in (0, 10):
        for dt, name in [(0, "SwiGlu"), (2, "DynamicQuant")]:
            events.append({"ph": "X", "name": name, "pid": 9, "tid": 3, "ts": t + dt, "dur": 1})
    # CPU/flow spans must never become device operations.
    events += [{"ph": "X", "name": "UnknownCpu", "pid": 99, "tid": 3, "ts": 1, "dur": 20}]
    payload = json.dumps(events if array else {"traceEvents": events, "displayTimeUnit": "ms"})
    path.write_text(payload[:-1] if broken else payload, encoding="utf-8")


@pytest.mark.parametrize("array", [True, False])
def test_trace_metadata_adapter_and_csv_match(tmp_path, array):
    path = tmp_path / "trace.json"
    trace(path, array=array)
    target = {"target": "host", "rank": 0, "device": 4, "format": "trace_view.json", "path": str(path)}
    ev, coverage = timeline.load_events({"targets": [target]}, tmp_path)
    assert len(ev) == 4
    assert coverage[0]["status"] == "available"
    assert ev[0]["stream"] == "3"
    csv_path = tmp_path / "kernel_details.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "Name",
                "Start Time(us)",
                "Duration(us)",
                "Stream ID",
                "Device_id",
            ],
        )
        writer.writeheader()
        for e in ev:
            writer.writerow(
                {
                    "Name": e["name"],
                    "Start Time(us)": e["start"],
                    "Duration(us)": e["duration"],
                    "Stream ID": "3",
                    "Device_id": 4,
                }
            )
    csv_events, _ = timeline.load_events(
        {"targets": [dict(target, format="kernel_details.csv", path=str(csv_path))]},
        tmp_path,
    )
    assert [e["name"] for e in ev] == [e["name"] for e in csv_events]
    assert timeline.discover(ev)[0]["occurrences"] == 2


@pytest.mark.parametrize("kind", ["truncated", "cpu_only", "db", "missing_stream", "invalid_time"])
def test_unavailable_is_not_empty_success(tmp_path, kind):
    p = tmp_path / "profile.json"
    trace(p, broken=kind == "truncated", cpu_only=kind == "cpu_only")
    fmt = "trace_view.json"
    if kind in {"missing_stream", "invalid_time"}:
        fmt = "kernel_details.csv"
        p.write_text(
            "Name,Start Time(us),Duration(us)"
            + (",Stream ID" if kind == "invalid_time" else "")
            + "\nSwiGlu,0,NaN"
            + (",1" if kind == "invalid_time" else "")
        )
    if kind == "db":
        fmt = "profiler.db"
    ev, cov = timeline.load_events(
        {"targets": [{"target": "host", "rank": 0, "device": 4, "format": fmt, "path": str(p)}]},
        tmp_path,
    )
    assert ev == []
    assert cov[0]["status"] == "unavailable"
    assert cov[0]["reason"]


def test_duplicate_sources_rejected(tmp_path):
    p = tmp_path / "trace.json"
    trace(p)
    t = {"target": "host", "rank": 0, "device": 4, "format": "trace_view.json", "path": str(p)}
    with pytest.raises(ValueError, match="one task source"):
        timeline.load_events({"targets": [t, t]}, tmp_path)


def test_pattern_timeline_hotspot_and_explicit_merge(tmp_path):
    p = tmp_path / "trace.json"
    trace(p)
    source = tmp_path / "model.py"
    source.write_text(
        "# separate branches; file keywords do not prove fusion\nx = hidden_states + residual\ny = rms_norm(x)\nz = npu_add_rms_norm(x, residual)\n"
    )
    manifest = {
        "targets": [{"target": "host", "rank": 0, "device": 4, "format": "trace_view.json", "path": str(p)}],
        "source_files": [{"path": str(source)}],
        "selected_hotspots": [{"id": "quant", "evidence_refs": ["hotspots.json#quant"]}],
    }
    result = combined.run(manifest, tmp_path)
    assert {s for h in result["hints"] for s in h["discovery_sources"]} == {
        "pattern",
        "timeline",
        "hotspot",
    }
    assert result["candidates"] == []  # Names and shape alone never merge.
    pattern = next(h for h in result["hints"] if h.get("pattern_id") == "residual-add-rmsnorm")
    assert pattern["source_evidence"]["existing_fusion_markers"]
    assert pattern["dependency_status"] == "unconfirmed"
    ids = [h["id"] for h in result["hints"]]
    record = {
        "hint_ids": ids,
        "operation_instances": ["a.py:call1", "a.py:call2"],
        "boundary": ["target=host/rank0", "phase=decode", "out=q,scale"],
        "evidence_refs": ["source-evidence.md"],
    }
    merged = combined.run(manifest, tmp_path, boundaries=[record])
    assert merged["candidates"][0]["discovery_sources"] == [
        "hotspot",
        "pattern",
        "timeline",
    ]
    assert merged["candidates"][0]["dependency_status"] == "unconfirmed"
    with pytest.raises(ValueError, match="unknown"):
        combined.run(manifest, tmp_path, boundaries=[dict(record, hint_ids=["missing"])])


def test_pattern_without_profile_is_still_a_source_lead(tmp_path):
    source = tmp_path / "model.py"
    source.write_text("return rms_norm(x + residual)\n")
    result = combined.run({"source_files": [{"path": str(source)}]}, tmp_path)
    assert result["hints"] and result["routes"]["timeline"]["status"] == "unavailable"
    assert result["hints"][0]["profile_signals"] == []


def test_cli_writes_real_json_and_summary(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"selected_hotspots": [{"id": "user-selected"}]}))
    out = tmp_path / "out"
    subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "discover_fusion_candidates.py"),
            "--manifest",
            str(manifest),
            "--output-dir",
            str(out),
        ],
        check=True,
    )
    result = json.loads((out / "fusion_hints.json").read_text())
    assert result["routes"]["hotspot"]["status"] == "available"
    assert "user-selected" in (out / "summary.md").read_text()


def test_streaming_trace_crosses_buffer_boundary(tmp_path):
    p = tmp_path / "large.json"
    # An individual long event crosses buffer boundaries; subsequent tasks survive.
    p.write_text(json.dumps({"traceEvents": [{"name": "x" * 70000}, {"name": "last"}]}))
    events = list(timeline.trace_events(p))
    assert len(events) == 2 and events[-1][1]["name"] == "last"


def test_instant_hardware_sync_splits_chain(tmp_path):
    p = tmp_path / "trace.json"
    trace(p)
    data = json.loads(p.read_text())
    for t in (1, 11):
        data["traceEvents"].append({"ph": "i", "name": "EventWait", "pid": 9, "tid": 3, "ts": t})
    p.write_text(json.dumps(data))
    events, coverage = timeline.load_events(
        {
            "targets": [
                {
                    "target": "host",
                    "rank": 0,
                    "device": 4,
                    "format": "trace_view.json",
                    "path": str(p),
                }
            ]
        },
        tmp_path,
    )
    assert coverage[0]["status"] == "available"
    assert timeline.discover(events) == []


@pytest.mark.parametrize("window", [[100, 200], [5, 4]])
def test_invalid_or_empty_window_reports_unavailable(tmp_path, window):
    p = tmp_path / "trace.json"
    trace(p)
    events, coverage = timeline.load_events(
        {
            "targets": [
                {
                    "target": "host",
                    "rank": 0,
                    "device": 4,
                    "format": "trace_view.json",
                    "path": str(p),
                    "window_us": window,
                }
            ]
        },
        tmp_path,
    )
    assert not events and coverage[0]["status"] == "unavailable"


def test_malformed_json_even_after_valid_events_is_unavailable(tmp_path):
    p = tmp_path / "trace.json"
    trace(p)
    p.write_text(p.read_text() + " garbage")
    ev, cov = timeline.load_events(
        {
            "targets": [
                {
                    "target": "host",
                    "rank": 0,
                    "device": 4,
                    "format": "trace_view.json",
                    "path": str(p),
                }
            ]
        },
        tmp_path,
    )
    assert not ev and cov[0]["status"] == "unavailable"


def test_same_name_different_metadata_remain_separate():
    events = []
    for t, shape in [(0, "8,128"), (10, "9,128"), (20, "8,128"), (30, "9,128")]:
        events += [
            event("SwiGlu", t, shape=shape),
            event("DynamicQuant", t + 2, shape=shape),
            event("MatMul", t + 4),
        ]
    hints = timeline.discover(events)
    assert len(hints) == 2 and all(h["occurrences"] == 2 for h in hints)


def test_boundaries_file_validation(tmp_path):
    p = tmp_path / "boundaries.json"
    p.write_text(json.dumps([{"hint_ids": ["x"]}]))
    with pytest.raises(ValueError, match="boundary requires"):
        combined.confirmed_boundaries(p)


def test_stream_parser_rejects_trailing_comma(tmp_path):
    p = tmp_path / "trace.json"
    p.write_text('{"traceEvents":[{},]}')
    with pytest.raises(ValueError):
        list(timeline.trace_events(p))


def test_nested_shape_metadata_is_preserved():
    a, b = event("SwiGlu", 0), event("DynamicQuant", 2)
    a["shape"] = timeline._get({"Input Shapes": [[8, 128], [8]]}, "Input Shapes")
    hints = timeline.discover([a, b, dict(a, start=a["start"] + 10), dict(b, start=b["start"] + 10)])
    assert json.loads(hints[0]["operators"][0]["shape"]) == [[8, 128], [8]]


@pytest.mark.parametrize(
    "manifest",
    [
        [],
        {"source_files": "path"},
        {"selected_hotspots": {}},
        {"targets": [None]},
        {"selected_hotspots": [{"id": "a"}, {"id": "a"}]},
    ],
)
def test_invalid_manifest_rejected(tmp_path, manifest):
    with pytest.raises(ValueError):
        combined.run(manifest, tmp_path)


@pytest.mark.parametrize(
    "pattern_id,source",
    [
        ("residual-add-rmsnorm", "rms_norm(x + residual)"),
        ("scaled-residual-add-rmsnorm", "rms_norm(branch * residual_multiplier + residual)"),
        ("swiglu-projection-activation", "silu(gate_up_proj(x))"),
        ("qk-norm-rope", "rotary_emb(q_norm(q), k_norm(k))"),
        ("hybrid-scale-combine", "attn_out * attn_out_mult + ssm_out * ssm_out_mult"),
        ("dual-affine", "(residual + residual_bias) * residual_scale"),
    ],
)
def test_each_pattern_returns_source_lines_not_semantic_proof(tmp_path, pattern_id, source):
    path = tmp_path / "model.py"
    path.write_text(source)
    result = combined.run({"source_files": [{"path": str(path)}]}, tmp_path)
    hint = next(h for h in result["hints"] if h.get("pattern_id") == pattern_id)
    assert hint["dependency_status"] == "unconfirmed"
    assert all(group[0]["line"] == 1 for group in hint["source_evidence"]["anchors"])
    assert result["coverage"]["source"][0]["sha256"]


def test_cli_summary_includes_unavailable_reason(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "targets": [
                    {
                        "target": "host",
                        "rank": 0,
                        "device": 4,
                        "format": "trace_view.json",
                        "path": "missing-trace.json",
                    }
                ]
            }
        )
    )
    out = tmp_path / "out"
    subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "discover_fusion_candidates.py"),
            "--manifest",
            str(manifest),
            "--output-dir",
            str(out),
        ],
        check=True,
    )
    assert "Unavailable" in (out / "summary.md").read_text()
    assert "missing-trace.json" in (out / "summary.md").read_text()
