"""Continuous observation contract: leased endpoints, native window and evidence."""

from hashlib import sha256
import json
from pathlib import Path

import pytest

from domain_agents.optix import observability


def test_targets_use_model_ports_and_separate_pd_roles():
    mixed = {
        "endpoint": {"host": "127.0.0.1", "port": 8100},
        "services": [{"id": "model", "node": "local", "role": "model",
                      "ports": [8100], "argv": ["vllm", "serve", "m", "--port", "8100"]}],
    }
    assert observability.targets_for(mixed, None) == [
        {"id": "model", "node": "local", "role": "mixed", "url": "http://127.0.0.1:8100/metrics", "dp": 1}]
    pd = {"services": [
        {"id": "p", "node": "p-node", "role": "prefill", "ports": [8101, 8201],
         "argv": ["vllm", "serve", "m", "--port=8101"]},
        {"id": "d", "node": "d-node", "role": "decode", "ports": [8102, 8202],
         "argv": ["vllm", "serve", "m", "--port=8102", "--data-parallel-size=2"]},
        {"id": "router", "role": "router"},
    ]}
    nodes = {"p-node": {"network": {"ip": "192.0.2.1"}},
             "d-node": {"network": {"ip": "192.0.2.2"}}}
    targets = observability.targets_for(pd, nodes)
    assert [(target["role"], target["url"], target["dp"]) for target in targets] == [
        ("prefill", "http://192.0.2.1:8101/metrics", 1),
        ("decode", "http://192.0.2.2:8102/metrics", 2),
    ]
    pd["services"][0]["argv"][-1] = "--port=9999"
    with pytest.raises(ValueError, match="port lease"):
        observability.targets_for(pd, nodes)


def sample(directory, identity, timestamp, counter, waiting):
    folder = directory / identity
    folder.mkdir(parents=True)
    raw = (
        "# TYPE vllm:requests_total counter\n"
        f"vllm:requests_total{{engine=\"0\"}} {counter}\n"
        "# TYPE vllm:num_requests_waiting gauge\n"
        f"vllm:num_requests_waiting{{engine=\"0\"}} {waiting}\n"
    ).encode()
    (folder / "metrics-before-0.prom").write_bytes(raw)
    (folder / "metrics-before.json").write_text(json.dumps({"instances": [{
        "status": "CAPTURED", "artifact_ref": "metrics-before-0.prom",
        "sha256": sha256(raw).hexdigest(),
        "started_unix": timestamp, "finished_unix": timestamp + 0.1,
    }]}), encoding="utf-8")


def test_series_uses_native_window_and_preserves_counter_and_gauge_semantics(tmp_path):
    raw = tmp_path / "raw"
    sample(raw, "000001", 8, 1, 99)
    sample(raw, "000002", 11, 10, 2)
    sample(raw, "000003", 13, 20, 4)
    sample(raw, "000004", 16, 99, 99)
    summary = observability._summarize_target(raw, (10, 15))
    assert summary["captured_samples"] == 4
    assert summary["in_window_samples"] == 2
    records = {row["metric"]: row for row in summary["series"]}
    assert records["vllm:requests_total"]["delta"] == 10
    assert records["vllm:requests_total"]["rate_per_second"] == 5
    waiting = records["vllm:num_requests_waiting"]
    assert waiting["max"] == 4 and waiting["mean"] == 3
    assert "delta" not in waiting
    assert waiting["labels"] == '{engine="0"}'
    assert observability._summarize_target(raw, None)["status"] == "unverified"


def test_observe_finishes_on_benchmark_failure_and_preserves_evidence(tmp_path, monkeypatch):
    target = {"id": "prefill", "node": "p", "role": "prefill", "url": "http://localhost:8100/metrics"}
    benchmark = tmp_path / "benchmark"
    benchmark.mkdir()
    (benchmark / "metrics-before.json").write_text(json.dumps({"instances": [{"finished_unix": 10}]}))
    (benchmark / "metrics-after.json").write_text(json.dumps({"instances": [{"started_unix": 15}]}))

    def fake_sample(_target, directory, stop, **_kwargs):
        sample(directory, "000001", 11, 10, 2)
        sample(directory, "000002", 13, 20, 4)
        stop.wait(2)

    monkeypatch.setattr(observability, "_sample", fake_sample)
    with pytest.raises(RuntimeError, match="benchmark failed"):
        with observability.observe(tmp_path, benchmark, [target]):
            raise RuntimeError("benchmark failed")
    summary = json.loads((tmp_path / observability.OBSERVATION_REF).read_text())
    assert summary["targets"][0]["in_window_samples"] == 2
    assert summary["window"]["scope"] == "native CLI including native warmups"
    assert (tmp_path / "observability" / summary["targets"][0]["series_ref"]).is_file()
    assert (tmp_path / "observability" / summary["targets"][0]["catalog_ref"]).is_file()

def test_sampler_reuses_aisbench_capture_and_archives_raw_response(tmp_path, monkeypatch):
    from threading import Event
    from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.metric_evidence import capture

    stop = Event()
    target = {"id": "model", "role": "mixed", "url": "http://localhost:8100/metrics"}
    raw = b"# TYPE vllm:requests_total counter\nvllm:requests_total 10\n"

    def actual_capture(instances, folder, phase, deadline, cancelled, **_kwargs):
        result = capture(instances, folder, phase, deadline, cancelled,
                         fetch=lambda *_args, **_kwargs: (200, raw))
        stop.set()
        return result

    monkeypatch.setattr(observability, "capture", actual_capture)
    observability._sample(target, tmp_path, stop)
    assert (tmp_path / "000001/metrics-before-0.prom").read_bytes() == raw
    assert json.loads((tmp_path / "000001/metrics-before.json").read_text())["instances"][0]["status"] == "CAPTURED"

def test_metadata_quality_and_trends_do_not_invent_missing_values(tmp_path):
    raw = tmp_path / "raw"
    snapshots = [
        (1, 'vllm:waiting{engine="0",model="m"} 2\n', 10),
        (3, 'vllm:waiting{model="m",engine="0"} NaN\n', 20),
        (5, '', 1),
        (9, 'vllm:waiting{model="m",engine="0"} 6\n', 2),
    ]
    for index, (timestamp, gauge, counter) in enumerate(snapshots):
        folder = raw / f"{index:06d}"
        folder.mkdir(parents=True)
        content = (
            "# HELP vllm:waiting Number of waiting requests\n"
            "# TYPE vllm:waiting gauge\n"
            "# UNIT vllm:waiting requests\n"
            + gauge
            + "# TYPE vllm:tokens counter\n"
            + f"vllm:tokens_total {counter}\n"
            + "unknown_total 7\n"
        ).encode()
        (folder / "metrics-before-0.prom").write_bytes(content)
        (folder / "metrics-before.json").write_text(json.dumps({"instances": [{
            "status": "CAPTURED", "artifact_ref": "metrics-before-0.prom",
            "sha256": sha256(content).hexdigest(),
            "started_unix": timestamp, "finished_unix": timestamp + 0.1,
        }]}), encoding="utf-8")

    report = observability._summarize_target(raw, (0, 10))
    catalog = report["metric_catalog"]
    assert catalog["vllm:waiting"]["help"] == "Number of waiting requests"
    assert catalog["vllm:waiting"]["unit"] == "requests"
    assert catalog["vllm:tokens"]["sample_names"] == ["vllm:tokens_total"]
    assert catalog["unknown_total"]["type"] == "unknown"

    rows = {row["metric"]: row for row in report["series"]}
    gauge = rows["vllm:waiting"]
    assert gauge["labels"] == '{engine="0",model="m"}'
    assert gauge["quality"]["valid_samples"] == 2
    assert gauge["quality"]["invalid_samples"] == 1
    assert gauge["quality"]["missing_samples"] == 1
    assert gauge["quality"]["time_coverage"] == pytest.approx(0.8)
    assert gauge["quality"]["max_gap_seconds"] == 8
    assert gauge["median"] == 4
    assert gauge["sample_p95"] == 6
    assert gauge["slope_per_second"] == pytest.approx(0.5)
    assert [segment["mean"] for segment in gauge["trend"]] == [2, 6]
    assert rows["vllm:tokens_total"]["counter_reset"] is True
    assert "delta" not in rows["vllm:tokens_total"]
    assert "rate_per_second" not in rows["unknown_total"]
    assert report["data_quality"]["nominal_expected_samples"] == 10
    assert report["data_quality"]["time_coverage"] == pytest.approx(0.8)

def test_histogram_family_conflict_and_response_failure_are_explicit(tmp_path):
    raw = tmp_path / "raw"
    for index, help_text in enumerate(("First meaning", "Changed meaning")):
        folder = raw / f"{index:06d}"
        folder.mkdir(parents=True)
        content = (
            f"# HELP vllm:conflict {help_text}\n"
            "# TYPE vllm:conflict gauge\n"
            f"vllm:conflict {index}\n"
            "# TYPE vllm:latency histogram\n"
            f'vllm:latency_bucket{{le="1"}} {index+2}\n'
        ).encode()
        (folder / "metrics-before-0.prom").write_bytes(content)
        (folder / "metrics-before.json").write_text(json.dumps({"instances": [{
            "status": "CAPTURED", "artifact_ref": "metrics-before-0.prom",
            "sha256": sha256(content).hexdigest(), "started_unix": index + 1,
            "finished_unix": index + 1.1}]}), encoding="utf-8")
    failed = raw / "000002"
    failed.mkdir()
    (failed / "capture-error.json").write_text(json.dumps({"code": "response_exceeds_limit"}))
    summary = observability._summarize_target(raw, (0, 5), 2)
    assert summary["status"] == "partial"
    assert summary["data_quality"]["nominal_expected_samples"] == 3
    assert summary["capture_failures"] == {"response_exceeds_limit": 1}
    assert summary["metadata_conflicts"] == ["vllm:conflict"]
    series = {row["metric"]: row for row in summary["series"]}
    assert series["vllm:conflict"]["status"] == "unverified"
    assert "mean" not in series["vllm:conflict"]
    assert series["vllm:latency_bucket"]["family_type"] == "histogram"
    assert series["vllm:latency_bucket"]["component"] == "bucket"
    assert series["vllm:latency_bucket"]["delta"] == 1


def test_sampler_waits_for_benchmark_window_and_reports_oversize(tmp_path, monkeypatch):
    from threading import Event

    benchmark = tmp_path / "benchmark"
    benchmark.mkdir()
    raw = tmp_path / "raw"
    raw.mkdir()
    stop = Event()
    waits = []

    def wait(interval):
        waits.append(interval)
        if len(waits) == 1:
            assert not list(raw.iterdir())
            (benchmark / "metrics-before.json").write_text("{}")
            return False
        stop.set()
        return True

    def request(*_args, **_kwargs):
        assert (benchmark / "metrics-before.json").is_file()
        raise ValueError("TRANSPORT_PROTOCOL_ERROR: HTTP body exceeds budget")

    monkeypatch.setattr(stop, "wait", wait)
    monkeypatch.setattr(observability, "request", request)
    target = {"id": "model", "role": "mixed", "url": "http://localhost:8100/metrics"}
    observability._sample(target, raw, stop, interval=3, benchmark=benchmark)
    assert waits == [0.1, 3]
    failure = json.loads((raw / "000001/capture-error.json").read_text())
    assert failure["code"] == "response_exceeds_limit"
