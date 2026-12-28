"""Per-trial vLLM metrics observation using the existing AISBench capture API."""

from contextlib import contextmanager
from hashlib import sha256
import json
import logging
import math
import re
from statistics import median, linear_regression
from threading import Event, Thread
import time
from urllib.parse import urlsplit

from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.http_probe import request
from domain_agents.aisbench.ascend_llm_cli.src.deploy_eval_v2.metric_evidence import capture
from domain_agents.common.model_service.manager import save
from tuner.final_compose import _flags_from_command

OBSERVATION_REF = "observability/summary.json"
SAMPLE_INTERVAL = 1.0
log = logging.getLogger(__name__)
_SAMPLE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{.*\})?\s+(\S+)(?:\s+\S+)?$")


def targets_for(deployment, pd_nodes):
    """Use only the endpoints of the validated, leased model services."""
    targets = []
    for service in deployment["services"]:
        role = service["role"]
        if role not in {"model", "prefill", "decode"}:
            continue
        flags = _flags_from_command(service["argv"])
        if pd_nodes is None:
            endpoint = deployment["endpoint"]
            host, port = endpoint["host"], endpoint["port"]
        else:
            node = pd_nodes[service["node"]]
            host = node["network"]["ip"]
            port = int(flags.get("port") or urlsplit(service["readiness"]["url"]).port)
        if port not in service["ports"]:
            raise ValueError("Metrics endpoint is outside the service port lease")
        host = f"[{host.strip('[]')}]" if ":" in host else host
        targets.append({"id": service["id"], "role": "mixed" if role == "model" else role,
                        "url": f"http://{host}:{port}/metrics",
                        "dp": int(flags.get("data-parallel-size", 1)), "node": service["node"]})
    return targets


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _window(benchmark):
    """Use AISBench's native CLI boundaries (including native warmups)."""
    try:
        before = _read(benchmark / "metrics-before.json")["instances"]
        after = _read(benchmark / "metrics-after.json")["instances"]
        start = max(item["finished_unix"] for item in before)
        end = min(item["started_unix"] for item in after)
        if start < end:
            return start, end
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def _metadata(text):
    catalog = {}
    for line in text.splitlines():
        fields = line.split(maxsplit=3)
        if len(fields) == 4 and fields[0] == "#" and fields[1] in {"TYPE", "HELP", "UNIT"}:
            catalog.setdefault(fields[2], {})[fields[1].lower()] = fields[3]
    return catalog


def _labels(text):
    """Canonicalize Prometheus label ordering while preserving unknown formats."""
    if not text:
        return ""
    pattern = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)=("(?:[^"\\]|\\.)*")')
    parts = pattern.findall(text[1:-1])
    # Preserve the whole literal when it is not a recognized comma-separated label set.
    compact = pattern.sub("", text[1:-1]).strip(" ,")
    if compact or len({name for name, _ in parts}) != len(parts):
        return text
    return "{" + ",".join(f"{name}={value}" for name, value in sorted(parts)) + "}"


def _series(text, catalog):
    for line in text.splitlines():
        match = _SAMPLE.fullmatch(line)
        if not match:
            continue
        name, labels, raw = match.groups()
        try:
            value = float(raw)
        except ValueError:
            value = None
        if value is not None and not math.isfinite(value):
            value = None
        family = name
        kind = catalog.get(name, {}).get("type", "untyped")
        for suffix in ("_total", "_bucket", "_sum", "_count"):
            if name.endswith(suffix):
                candidate = name[:-len(suffix)]
                if catalog.get(candidate, {}).get("type") in {"counter", "histogram", "summary"}:
                    family, kind = candidate, "counter"
                    break
        yield (name, _labels(labels), kind, family), value


def _counter_stats(points):
    if len(points) < 2:
        return {}
    values = [value for _, value in points]
    elapsed = points[-1][0] - points[0][0]
    reset = any(right < left for left, right in zip(values, values[1:]))
    result = {"counter_reset": reset}
    if not reset and elapsed > 0:
        result.update(delta=values[-1] - values[0], rate_per_second=(values[-1] - values[0]) / elapsed)
    return result


def _statistics(points, kind):
    values = [value for _, value in points]
    result = {"first": values[0], "last": values[-1], "min": min(values), "max": max(values),
              "mean": sum(values) / len(values), "median": median(values),
              "peak_unix": points[values.index(max(values))][0]}
    if kind == "counter":
        result.update(_counter_stats(points))
    elif kind == "gauge":
        result["sample_p95"] = sorted(values)[math.ceil(0.95 * len(values)) - 1]
        if points[-1][0] > points[0][0]:
            result["slope_per_second"] = linear_regression(
                [timestamp - points[0][0] for timestamp, _ in points], values
            ).slope
    return result


def _quality(points, observed, available, window):
    values = [point for point in points if point[1] is not None]
    times = [timestamp for timestamp, _ in values]
    span = times[-1] - times[0] if times else 0
    return {
        "observed_samples": observed,
        "valid_samples": len(values),
        "invalid_samples": observed - len(values),
        "missing_samples": available - observed,
        "valid_fraction": len(values) / available if available else None,
        "missing_fraction": (available - observed) / available if available else None,
        "time_coverage": span / (window[1] - window[0]) if window else None,
        "max_gap_seconds": max((b - a for a, b in zip(times, times[1:])), default=None),
    }


def _trend(points, window, kind):
    # Equal time segments show the load evolution without inventing empty samples.
    start, end = window
    width = (end - start) / 4
    segments = [[] for _ in range(4)]
    for timestamp, value in points:
        segments[min(3, max(0, int((timestamp - start) / width)))].append((timestamp, value))
    return [{"start_unix": start + index * width, "end_unix": start + (index + 1) * width,
             "samples": len(segment), **_statistics(segment, kind)}
            for index, segment in enumerate(segments) if segment]


def _sample(target, directory, stop, *, interval=SAMPLE_INTERVAL, benchmark=None):
    # AISBench's marker is written immediately before invoking native benchmark CLI.
    # Wait locally; do not issue network requests during service/tester preparation.
    if benchmark is not None:
        while True:
            path = benchmark() if callable(benchmark) else benchmark
            if path is not None and (path / "metrics-before.json").is_file():
                benchmark = path
                break
            if stop.wait(min(interval, 0.1)):
                return
    sequence = 0
    while not stop.is_set():
        if benchmark is not None and (benchmark / "metrics-after.json").is_file():
            break
        sequence += 1
        sample = directory / f"{sequence:06d}"
        sample.mkdir(parents=True)
        failure = {}

        def fetch(*args, **kwargs):
            try:
                status, data = request(*args, **kwargs)
                if status != 200:
                    failure.update(code="http_status", error=f"HTTP {status}")
                return status, data
            except Exception as exc:
                code = "response_exceeds_limit" if "HTTP body exceeds budget" in str(exc) else "capture_failed"
                failure.update(code=code, error=str(exc))
                raise

        try:
            report = capture([target], sample, "before", time.monotonic() + 5, stop, fetch=fetch)
            if report["instances"][0]["status"] != "CAPTURED" and not failure:
                failure.update(code="capture_unverified", error="AISBench metrics capture unverified")
        except Exception as exc:
            if not failure:
                failure.update(code="capture_failed", error=str(exc))
        if failure and not stop.is_set():
            save(sample / "capture-error.json", failure)
        stop.wait(interval)


def _summarize_target(directory, window, interval=SAMPLE_INTERVAL):
    series = {}
    catalog = {}
    captured = attempted = inside = window_attempts = 0
    sample_times = []
    failures = {}
    for folder in sorted(directory.iterdir()):
        if not folder.is_dir():
            continue
        attempted += 1
        error_path = folder / "capture-error.json"
        if error_path.is_file():
            try:
                code = _read(error_path).get("code", "capture_failed")
                failures[code] = failures.get(code, 0) + 1
            except (OSError, ValueError, TypeError):
                failures["capture_failed"] = failures.get("capture_failed", 0) + 1
        try:
            item = _read(folder / "metrics-before.json")["instances"][0]
            in_window = window is not None and (
                window[0] <= item["started_unix"] <= item["finished_unix"] <= window[1])
            window_attempts += int(in_window)
            if item["status"] != "CAPTURED":
                continue
            captured += 1
            if not in_window:
                continue
            path = folder / item["artifact_ref"]
            if path.is_symlink() or path.resolve().parent != folder.resolve():
                continue
            raw_bytes = path.read_bytes()
            if sha256(raw_bytes).hexdigest() != item["sha256"]:
                continue
            raw = raw_bytes.decode("utf-8")
            inside += 1
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            continue
        timestamp = item["started_unix"]
        sample_times.append(timestamp)
        metadata = _metadata(raw)
        for family, fields in metadata.items():
            previous = catalog.setdefault(family, fields.copy())
            for key, value in fields.items():
                if key in previous and previous[key] != value:
                    previous["metadata_conflict"] = True
                else:
                    previous[key] = value
        snapshot = {}
        for key, value in _series(raw, metadata):
            snapshot[key] = value if key not in snapshot else None
        for key, value in snapshot.items():
            series.setdefault(key, []).append((timestamp, value))

    evidence = []
    for (name, labels, kind, family), observations in sorted(series.items()):
        observations.sort(key=lambda item: item[0])
        points = [(timestamp, value) for timestamp, value in observations if value is not None]
        family_meta = catalog.setdefault(family, {"type": "unknown"})
        family_type = family_meta.get("type", "unknown")
        conflict = family_meta.get("metadata_conflict", False)
        component = name[len(family) + 1:] if name.startswith(family + "_") else None
        row = {"metric": name, "labels": labels, "kind": kind, "family": family,
               "family_type": family_type, "component": component,
               "status": "unverified" if conflict or len(points) < 2 else "captured",
               "samples": len(points), "quality": _quality(observations, len(observations), inside, window)}
        if conflict:
            row["reason"] = "metadata_conflict"
        if points and not conflict:
            row.update(_statistics(points, kind))
            row["trend"] = _trend(points, window, kind)
        evidence.append(row)
        names = family_meta.setdefault("sample_names", [])
        if name not in names:
            names.append(name)
        family_meta["series_count"] = family_meta.get("series_count", 0) + 1
    sample_times.sort()
    nominal = math.ceil((window[1] - window[0]) / interval) if window else None
    valid_series = any(row["status"] == "captured" for row in evidence)
    conflicts = [family for family, meta in catalog.items() if meta.get("metadata_conflict")]
    status = "unverified"
    if inside >= 2 and valid_series:
        status = "partial" if conflicts or failures or window_attempts > inside else "captured"
    return {"attempted_samples": attempted, "captured_samples": captured, "in_window_samples": inside,
            "data_quality": {
                "nominal_expected_samples": nominal,
                "in_window_attempts": window_attempts,
                "unverified_in_window_samples": window_attempts - inside,
                "nominal_sampling_gap": max(0, nominal - inside) if nominal is not None else None,
                "time_coverage": (sample_times[-1] - sample_times[0]) / (window[1] - window[0])
                if sample_times and window else None,
                "max_gap_seconds": max((b - a for a, b in zip(sample_times, sample_times[1:])), default=None),
            },
            "status": status, "capture_failures": failures, "metadata_conflicts": conflicts,
            "metric_catalog": catalog, "series": evidence}


def _publish(directory, benchmark, targets, interval):
    window = _window(benchmark)
    results = []
    for target in targets:
        raw = directory / target["id"]
        try:
            summary = _summarize_target(raw, window, interval)
            result_path = raw / "series.json"
            save(raw / "metric-catalog.json", summary.pop("metric_catalog"))
            save(result_path, summary)
            result = {"status": summary["status"], "in_window_samples": summary["in_window_samples"],
                      "series_ref": f"{target['id']}/series.json", "raw_ref": target["id"],
                      "catalog_ref": f"{target['id']}/metric-catalog.json",
                      "data_quality": summary["data_quality"],
                      "capture_failures": summary["capture_failures"],
                      "metadata_conflicts": summary["metadata_conflicts"]}
        except (OSError, ValueError, KeyError, TypeError) as exc:
            result = {"status": "unverified", "error": str(exc)}
        results.append({**target, **result})
    captured = sum(row["status"] == "captured" for row in results)
    status = ("captured" if captured and captured == len(results)
              else "partial" if any(row["status"] in {"captured", "partial"} for row in results)
              else "unverified")
    save(directory / "summary.json", {
        "schema_version": 1,
        "status": status, "sample_interval_seconds": interval,
        "window": {"start_unix": window[0], "end_unix": window[1],
                   "scope": "native CLI including native warmups"} if window else None,
        "targets": results,
    })


@contextmanager
def observe(folder, benchmark, targets, *, interval=SAMPLE_INTERVAL):
    """Observe the evaluation without owning or changing the service lifecycle."""
    directory = folder / "observability"
    stop = Event()
    workers = []
    try:
        directory.mkdir()
        for target in targets:
            raw = directory / target["id"]
            raw.mkdir()
            worker = Thread(target=_sample, args=(target, raw, stop),
                            kwargs={"interval": interval, "benchmark": benchmark}, daemon=True)
            worker.start()
            workers.append(worker)
    except (OSError, RuntimeError) as exc:
        log.warning("Unable to start OptiX metrics sampler: %s", exc)
    try:
        yield
    finally:
        stop.set()
        for worker in workers:
            worker.join()
        try:
            path = benchmark() if callable(benchmark) else benchmark
            if path is not None:
                _publish(directory, path, targets, interval)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            log.warning("Unable to publish OptiX metrics evidence: %s", exc)


def start_observer(folder, runtime, targets, interval, timeout):
    import subprocess
    import sys

    request = folder / "observation-request.json"
    save(request, {"runtime": str(runtime), "targets": targets, "interval": interval,
                   "deadline": time.time() + timeout})
    with (folder / "observation.log").open("ab") as log_file:
        subprocess.Popen([sys.executable, "-m", __name__, str(request)],
                         stdin=subprocess.DEVNULL, stdout=log_file, stderr=log_file,
                         start_new_session=True)


def finish_observer(folder):
    if not (folder / "observation-request.json").is_file():
        return
    (folder / "observation-stop").touch()
    deadline = time.monotonic() + 10
    while not (folder / "observation-done").exists() and time.monotonic() < deadline:
        time.sleep(0.1)


def _run_observer(request):
    from pathlib import Path
    spec = json.loads(request.read_text(encoding="utf-8"))
    folder = request.parent
    runtime = Path(spec["runtime"])

    def benchmark():
        paths = list(runtime.glob("results/*/benchmark"))
        return paths[0] if len(paths) == 1 else None

    try:
        with observe(folder, benchmark, spec["targets"], interval=spec["interval"]):
            while not (folder / "observation-stop").exists() and time.time() < spec["deadline"]:
                time.sleep(0.2)
    finally:
        (folder / "observation-done").touch()


if __name__ == "__main__":
    from pathlib import Path
    import sys
    _run_observer(Path(sys.argv[1]))
