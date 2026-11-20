"""Fixed-topology PD hyperparameter trials owned by the OptiX domain.

The role proposes candidates using OptiX knowledge; this adapter executes real
paired measurements. It does not pretend that OptiX's single-server optimizer
can launch a distributed graph.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

from domain_agents.common.model_service.manager import DeploymentManager, save
from domain_agents.common.model_service.plan import fingerprint, validate_plan
from domain_agents.optix.benchmark_spec import perf_args
from domain_agents.optix.delivery import _flags
from domain_agents.optix.pd_baseline import load_pd_baseline
from domain_agents.optix.pd_delta import measured_throughput_effect, pd_parameter_delta


SEARCH_FLAGS = frozenset({"max-num-batched-tokens", "max-num-seqs"})
CLEANUP_RESERVE = 300


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def authorized(brief, path):
    path = Path(path).resolve()
    if path not in {Path(p).resolve() for p in brief["process"]["read_only_paths"]}:
        raise ValueError(f"input is not authorized for reading: {path}")
    return path


def candidate_plan(baseline, candidate, constraints):
    """Only per-service scheduling limits may vary; keep every other field exact."""
    if not isinstance(candidate, dict) or set(candidate) != {"services"}:
        raise ValueError("candidate must contain only a services map")
    changes = candidate["services"]
    if not isinstance(changes, dict) or not changes:
        raise ValueError("candidate services must be a nonempty map")
    plan = validate_plan(baseline)
    services = {s["id"]: s for s in plan["services"]}
    forbidden = set(constraints["forbidden_changes"])
    for key, flags in changes.items():
        if key not in services or services[key]["role"] not in {"prefill", "decode"}:
            raise ValueError("candidate must name an existing prefill/decode service")
        if not isinstance(flags, dict) or not flags or set(flags) - SEARCH_FLAGS:
            raise ValueError("candidate may change only batching flags")
        if forbidden & flags.keys():
            raise ValueError("candidate changes a forbidden flag")
        service = services[key]
        old_flags = _flags(service["argv"])
        for name, value in flags.items():
            if type(value) is not int or not 1 <= value <= 2**31 - 1:
                raise ValueError("batching values must be positive bounded integers")
            if name in old_flags:
                index = service["argv"].index("--" + name)
                if old_flags[name] is True:
                    raise ValueError("baseline batching flag has no value")
                service["argv"][index + 1] = str(value)
            else:
                service["argv"] += ["--" + name, str(value)]
    pd_parameter_delta(baseline, plan)
    return validate_plan(plan)


def prepare_pd(brief):
    """Freeze a bounded run context without contacting or starting remote services."""
    workspace = Path(brief["process"]["workspace_dir"]).resolve()
    directory = workspace / "evidence" / "optix-pd"
    if not directory.resolve().is_relative_to(workspace):
        raise ValueError("PD context escapes workspace")
    if directory.exists():
        raise ValueError("existing PD context: refusing to reset its budget or trials")
    baseline = load_pd_baseline(brief)
    for service in baseline["services"]:
        if service["role"] in {"prefill", "decode"}:
            _flags(service["argv"])
    # A deployment may have been resolved with a longer lease than this domain.
    baseline["lease_seconds"] = min(baseline["lease_seconds"], brief["resource_grant"]["lease_window_s"])
    validate_plan(baseline, brief["resource_grant"])
    constraints = brief["objective"]["constraints"]
    if set(constraints["forbidden_changes"]) - SEARCH_FLAGS - {"tp_degree"}:
        raise ValueError("unsupported forbidden_changes constraint")
    if set(constraints["no_regression_axes"]) - {"ttft", "tpot"}:
        raise ValueError("unsupported no_regression_axes constraint")
    if brief["objective"]["maximize"] not in {"throughput_qps", "output_tokens_per_second"}:
        raise ValueError("PD search currently maximizes output token throughput")
    ref = brief["measurement_protocol"]["bench_protocol"]
    raw = authorized(brief, ref["spec_file"]["path"]).read_bytes()
    perf_args(brief, raw)
    spec = json.loads(raw)
    if spec.get("aisbench_config") is not None:
        raise ValueError("custom AISBench configs cannot override the frozen workload")
    recipe = read(authorized(brief, brief["baseline_reference"]["launch"]["recipe_ref"]))
    tokenizer = (recipe.get("aisbench_args") or {}).get("model_path")
    if not tokenizer or not Path(tokenizer, "tokenizer_config.json").is_file():
        raise ValueError("resolved aisbench_args.model_path must contain a controller-readable tokenizer")
    golden_required = constraints["golden_pass_required"] or brief["measurement_protocol"]["golden_check"]
    if golden_required:
        golden = spec.get("golden") or {}
        dataset = golden.get("dataset")
        if not isinstance(dataset, dict):
            raise ValueError("golden validation requires a frozen golden dataset")
        from tuner.domains.bench_spec import sha256_of

        if sha256_of(Path(dataset["path"])) != dataset["sha256"]:
            raise ValueError("golden dataset sha256 mismatch")
        if (set(golden) - {"mode", "dataset", "max_out_tokens", "batch", "request_rate", "model_task", "temperature", "seed"}
                or golden.get("mode") != "golden" or golden.get("batch") != 1 or golden.get("temperature") != 0):
            raise ValueError("unsupported frozen golden semantics")
        if (type(golden.get("max_out_tokens")) is not int or golden["max_out_tokens"] < 1
                or type(golden.get("seed")) is not int or golden["seed"] < 0
                or not isinstance(golden.get("model_task"), str) or not golden["model_task"]
                or type(golden.get("request_rate")) not in (int, float)
                or not math.isfinite(golden["request_rate"]) or golden["request_rate"] < 0):
            raise ValueError("invalid frozen golden generation settings")
    seconds = float(os.environ["TUNER_DOMAIN_E2E_TIMEOUT_S"])
    if not math.isfinite(seconds) or seconds <= CLEANUP_RESERVE:
        raise ValueError("invalid lease self-stop budget")
    now = time.time()
    deadline = min(float(os.environ.get("TUNER_OPTIX_DEADLINE_EPOCH", now + seconds)),
                   now + seconds, now + brief["resource_grant"]["lease_window_s"])
    if not math.isfinite(deadline) or deadline - now <= CLEANUP_RESERVE:
        raise ValueError("insufficient lease time for trials and cleanup")
    rounds = int(os.environ.get("TUNER_OPTIX_MAX_ROUNDS", "2"))
    if rounds < 1:
        raise ValueError("TUNER_OPTIX_MAX_ROUNDS must be positive")
    slo = dict(constraints.get("latency_slo") or {})  # milliseconds, from the brief
    for axis in ("ttft", "tpot"):
        supplied = os.environ.get(f"TUNER_OPTIX_{axis.upper()}_SLO")  # legacy env uses seconds
        if axis not in slo and supplied:
            slo[axis] = float(supplied) * 1000
    if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in slo.values()):
        raise ValueError("latency SLO must be positive finite milliseconds")
    context = {
        "mode": "pd_disaggregated", "brief_sha256": fingerprint(brief),
        "baseline": baseline, "benchmark_spec": ref, "spec": spec,
        "recipe": recipe, "deadline_epoch": deadline, "cleanup_reserve_s": CLEANUP_RESERVE,
        "max_trials": rounds * 2, "measure_runs": max(3, brief["measurement_protocol"]["measure_runs"]),
        "warmup_runs": brief["measurement_protocol"]["warmup_runs"],
        "golden_required": golden_required, "latency_slo_ms": slo,
        "search_flags": sorted(SEARCH_FLAGS), "run_dir": str(directory),
    }
    if any(type(context[k]) is not int or context[k] < 0 for k in ("measure_runs", "warmup_runs")):
        raise ValueError("measurement repeat counts must be nonnegative integers")
    directory.mkdir(parents=True, exist_ok=False)
    save(directory / "context.json", context)
    return context


class PDSearch:
    def __init__(self, brief, *, manager=None, benchmark=None):
        self.brief = brief
        self.workspace = Path(brief["process"]["workspace_dir"]).resolve()
        self.directory = self.workspace / "evidence" / "optix-pd"
        if not self.directory.resolve().is_relative_to(self.workspace):
            raise ValueError("PD context escapes workspace")
        self.context = read(self.directory / "context.json")
        if self.context["brief_sha256"] != fingerprint(brief):
            raise ValueError("PD context belongs to another brief")
        expected = load_pd_baseline(brief)
        expected["lease_seconds"] = min(expected["lease_seconds"], brief["resource_grant"]["lease_window_s"])
        validate_plan(expected, brief["resource_grant"])
        recipe = read(authorized(brief, brief["baseline_reference"]["launch"]["recipe_ref"]))
        protocol = brief["measurement_protocol"]["bench_protocol"]
        raw = authorized(brief, protocol["spec_file"]["path"]).read_bytes()
        perf_args(brief, raw)
        if (self.context["baseline"] != expected or self.context["recipe"] != recipe
                or self.context["benchmark_spec"] != protocol or self.context["spec"] != json.loads(raw)):
            raise ValueError("PD context differs from frozen deployment or workload")
        registry = self.workspace / "evidence" / "model-service"
        if not registry.resolve().is_relative_to(self.workspace):
            raise ValueError("service registry escapes workspace")
        self.manager = manager or DeploymentManager(registry)
        if benchmark is None:
            from domain_agents.optix.pd_benchmark import AISBench

            benchmark = AISBench(self.context)
        self.benchmark = benchmark

    def remaining(self):
        seconds = self.context["deadline_epoch"] - time.time() - CLEANUP_RESERVE
        if seconds <= 0:
            raise ValueError("PD trial budget exhausted; cleanup reserve reached")
        return seconds

    def _snapshot(self, plan):
        from tuner.executors.benchmark import _deployment_identity

        state = self.manager.status(health=True)
        if (state["state"] != "ready" or state["plan_sha256"] != fingerprint(plan)
                or time.time() >= state["deadline_epoch"]):
            raise ValueError("whole PD deployment is not ready or lease expired")
        identity = _deployment_identity(state)
        if set(identity["services"]) != {s["id"] for s in plan["services"]}:
            raise ValueError("missing PD service receipts")
        for row in identity["services"].values():
            if any(row.get(key) is None for key in ("pid", "pgid", "start")):
                raise ValueError("missing process identity in PD service receipt")
        return copy.deepcopy(state), identity

    def _measure(self, plan, directory):
        self.remaining()
        result = {"deployment": plan, "samples": []}
        try:
            self.manager.start(plan, grant=self.brief["resource_grant"],
                               deadline_epoch=self.context["deadline_epoch"] - CLEANUP_RESERVE)
            identity = None
            count = self.context["warmup_runs"] + self.context["measure_runs"]
            for index in range(count):
                before, ident = self._snapshot(plan)
                result.setdefault("runtime_nodes", before["deployment"]["nodes"])
                if identity is not None and identity != ident:
                    raise ValueError("PD graph restarted between measurement repeats")
                identity = ident
                folder = directory / f"perf-{index}"
                save(folder / "deployment-before.json", before)
                timeout = min(self.remaining(), before["deadline_epoch"] - time.time())
                if timeout <= 0:
                    raise ValueError("deployment lease expired before benchmark")
                metrics = self.benchmark.perf(plan, folder, timeout)
                after, current = self._snapshot(plan)
                save(folder / "deployment-after.json", after)
                if current != identity:
                    raise ValueError("PD graph changed during measurement")
                validate_metrics(metrics)
                save(folder / "metrics.json", metrics)
                if index >= self.context["warmup_runs"]:
                    result["samples"].append(metrics)
            if self.context["golden_required"]:
                folder = directory / "golden"
                before, current = self._snapshot(plan)
                save(folder / "deployment-before.json", before)
                if current != identity:
                    raise ValueError("PD graph changed before golden validation")
                timeout = min(self.remaining(), before["deadline_epoch"] - time.time())
                if timeout <= 0:
                    raise ValueError("deployment lease expired before golden")
                result["predictions"] = self.benchmark.golden(plan, folder, timeout)
                save(folder / "predictions.json", result["predictions"])
                after, current = self._snapshot(plan)
                save(folder / "deployment-after.json", after)
                if current != identity:
                    raise ValueError("PD graph changed during golden validation")
            self.remaining()
            result.update(aggregate(result["samples"]))
            result["benchmark_spec"] = self.context["benchmark_spec"]
            result["identity"] = identity
        finally:
            # A failed/unknown stop propagates and blocks subsequent starts.
            stopped = self.manager.stop()
            save(directory / "cleanup.json", stopped)
        return result

    def trial(self, candidate):
        # One controller owns the registry for the entire baseline/candidate pair.
        with self.manager.exclusive():
            self.remaining()
            old = self.manager.read()
            if old and old["state"] != "stopped":
                raise ValueError("previous PD trial has not confirmed cleanup")
            existing = list(self.directory.glob("trial-*/trial.json"))
            if len(existing) >= self.context["max_trials"]:
                raise ValueError("PD candidate budget exhausted")
            baseline = self.context["baseline"]
            plan = candidate_plan(baseline, candidate, self.brief["objective"]["constraints"])
            delta = pd_parameter_delta(baseline, plan)
            if not delta:
                raise ValueError("candidate does not change any parameter")
            directory = self.directory / ("trial-" + fingerprint(plan)[:16])
            if directory.exists():
                raise ValueError("candidate already attempted; inspect its evidence")
            record = {"candidate": candidate, "deployment": plan, "delta": delta, "eligible": False}
            save(directory / "trial.json", record)  # intent survives crashes
            try:
                record["baseline"] = self._measure(baseline, directory / "baseline")
                record["measured"] = self._measure(plan, directory / "candidate")
                if record["baseline"]["runtime_nodes"] != record["measured"]["runtime_nodes"]:
                    raise ValueError("PD runtime node/container bindings changed between paired deployments")
                record.update(assess(self.brief, self.context, record["baseline"], record["measured"]))
            except BaseException as exc:
                record["error"] = str(exc)
                raise
            finally:
                save(directory / "trial.json", record)
            return record

    def export(self):
        with self.manager.exclusive():
            state = self.manager.read()
            if state and state["state"] != "stopped":
                raise ValueError("cannot deliver before all PD services have stopped")
            winners = []
            for path in sorted(self.directory.glob("trial-*/trial.json")):
                record = read(path)
                if record.get("error") or not record.get("eligible"):
                    continue
                plan = candidate_plan(self.context["baseline"], record["candidate"],
                                      self.brief["objective"]["constraints"])
                if plan != record["deployment"] or record["measured"]["deployment"] != plan:
                    raise ValueError("trial deployment differs from measured candidate")
                for key, expected in (("baseline", self.context["baseline"]), ("measured", plan)):
                    measured = record[key]
                    if measured["deployment"] != expected or measured["benchmark_spec"] != self.context["benchmark_spec"]:
                        raise ValueError("trial baseline or workload changed")
                    if len(measured["samples"]) != self.context["measure_runs"]:
                        raise ValueError("trial has insufficient measurement repeats")
                    for sample in measured["samples"]:
                        validate_metrics(sample)
                    if any(measured[k] != v for k, v in aggregate(measured["samples"]).items()):
                        raise ValueError("trial summary differs from measured samples")
                    folder = path.parent / ("baseline" if key == "baseline" else "candidate")
                    if read(folder / "cleanup.json").get("state") != "stopped":
                        raise ValueError("trial cleanup is not confirmed")
                    from tuner.executors.benchmark import _deployment_identity

                    for index, sample in enumerate(measured["samples"], start=self.context["warmup_runs"]):
                        receipt_dir = folder / f"perf-{index}"
                        if read(receipt_dir / "metrics.json") != sample:
                            raise ValueError("trial sample differs from measurement evidence")
                        for name in ("deployment-before.json", "deployment-after.json"):
                            state = read(receipt_dir / name)
                            if (state["state"] != "ready" or state["plan_sha256"] != fingerprint(expected)
                                    or _deployment_identity(state) != measured["identity"]):
                                raise ValueError("measurement deployment identity changed")
                    if self.context["golden_required"]:
                        if read(folder / "golden/predictions.json") != measured["predictions"]:
                            raise ValueError("trial golden differs from measurement evidence")
                        for name in ("deployment-before.json", "deployment-after.json"):
                            state = read(folder / "golden" / name)
                            if (state["state"] != "ready" or state["plan_sha256"] != fingerprint(expected)
                                    or _deployment_identity(state) != measured["identity"]):
                                raise ValueError("golden deployment identity changed")
                assessed = assess(self.brief, self.context, record["baseline"], record["measured"])
                if assessed != {key: record[key] for key in assessed} or not assessed["eligible"]:
                    raise ValueError("trial assessment differs from measured evidence")
                winners.append((record["measured"]["output_tokens_per_second"], path, record))
            if not winners:
                raise ValueError("no measured PD candidate passed constraints and noise threshold")
            _, path, best = max(winners, key=lambda item: item[0])
            recipe = copy.deepcopy(self.context["recipe"])
            recipe["deployment"] = copy.deepcopy(best["deployment"])
            # Export the measured immutable container bindings, including IDs
            # discovered from a name-only baseline recipe.
            recipe["deployment"]["nodes"] = best["measured"]["runtime_nodes"]
            # Preserve resolver compatibility fields, deriving the legacy launch
            # mirror from the winning compute service. Deployment stays authoritative.
            primary = next(s for s in best["deployment"]["services"] if s["role"] == "prefill")
            recipe["serve_command"] = primary["argv"]
            recipe["env"] = primary.get("env", {})
            content = json.dumps(recipe, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
            proposal = {
                "id": "optix-pd-best", "priority": 1, "title": "OptiX P/D 多机实测最佳配置",
                "kind": "config_snapshot",
                "change": {"serving_flags": {}, "env": {}, "files": [{
                    "path": "deployment/optix-pd-resolved.json", "content": content,
                    "sha256": hashlib.sha256(content.encode()).hexdigest(),
                }]},
                "rationale": "固定 P/D 拓扑，按服务调整批处理参数；采用冻结负载的成对整网实测。",
                "evidence_refs": [str(path.relative_to(self.workspace))],
                "expected_effect": {"metric": self.brief["objective"]["maximize"],
                                    "delta_pct": best["effect"]["delta_pct"], "confidence": "low",
                                    "conditions": "当前租借拓扑与冻结负载；域内实测声明"},
                "internal_validation": {"self_tested": True, "protocol": "PD paired AISBench median",
                                        "observed": best},
                "reversible": True, "artifacts": [str(path.relative_to(self.workspace))],
            }
            from tuner.domains.result import validate_domain_proposal

            errors = validate_domain_proposal(proposal, path="proposal")
            if errors:
                raise ValueError(f"invalid PD proposal: {errors}")
            save(self.workspace / "proposals" / "optix-best.json", proposal)
            save(self.directory / "best_result.json", {"source_ref": str(path.relative_to(self.workspace)), **best})
            return {"proposal": "proposals/optix-best.json", "candidate": proposal["id"]}


def validate_metrics(metrics):
    if metrics.get("metric_stage") != "stable" or metrics.get("failed_requests") != 0:
        raise ValueError("AISBench did not establish a successful stable-stage measurement")
    if metrics.get("stable_confidence_ok") is not True or metrics.get("stable_sample_count", 0) < 10:
        raise ValueError("AISBench stable samples/confidence are insufficient")
    for key in ("output_throughput", "median_ttft_ms", "median_tpot_ms"):
        value = metrics.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"missing or invalid measured {key}")


def aggregate(samples):
    throughput = [sample["output_throughput"] for sample in samples]
    center = median(throughput)
    # Conservative small-sample uncertainty; never promote gains inside the range.
    return {"output_tokens_per_second": center,
            "noise_band_pct": (max(throughput) - min(throughput)) / center * 100,
            "latency_ms": {axis: median(s[f"median_{axis}_ms"] for s in samples) for axis in ("ttft", "tpot")}}


def assess(brief, context, baseline, measured):
    effect = measured_throughput_effect(baseline, measured)
    reasons = []
    if baseline.get("runtime_nodes") != measured.get("runtime_nodes"):
        reasons.append("PD runtime node/container bindings changed")
    noise = max(baseline["noise_band_pct"], measured["noise_band_pct"], brief["baseline_reference"]["noise_band_pct"])
    if effect["delta_pct"] <= noise:
        reasons.append("throughput gain does not exceed measured noise")
    for axis, limit in context["latency_slo_ms"].items():
        if measured["latency_ms"][axis] > limit:
            reasons.append(f"{axis} exceeds absolute SLO")
    for axis in brief["objective"]["constraints"]["no_regression_axes"]:
        if measured["latency_ms"][axis] > baseline["latency_ms"][axis] * 1.05:
            reasons.append(f"{axis} regressed by more than 5%")
    golden_pass = None
    if context["golden_required"]:
        old, new = baseline.get("predictions"), measured.get("predictions")
        golden_pass = bool(old) and old == new and all(isinstance(x, str) and x for x in old)
        if not golden_pass:
            reasons.append("golden outputs differ or are missing")
    return {"effect": effect, "golden_pass": golden_pass, "eligible": not reasons, "rejection_reasons": reasons}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("trial", "export"))
    parser.add_argument("--brief", required=True, type=Path)
    parser.add_argument("--candidate", type=Path)
    args = parser.parse_args(argv)
    try:
        from tuner.domains.handoff import validate_domain_brief

        brief = read(args.brief)
        if validate_domain_brief(brief, path="brief") or brief.get("domain") != "hyperparam":
            raise ValueError("invalid hyperparam brief")
        workspace = Path(brief["process"]["workspace_dir"]).resolve()
        if args.brief.resolve().parent != workspace:
            raise ValueError("brief must be inside workspace")
        search = PDSearch(brief)
        if args.action == "trial":
            if args.candidate is None or not args.candidate.resolve().is_relative_to(workspace):
                raise ValueError("trial needs a candidate JSON inside workspace")
            result = search.trial(read(args.candidate))
        else:
            result = search.export()
    except (OSError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired) as exc:
        print(f"PD search failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
