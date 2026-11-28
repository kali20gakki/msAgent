"""Dispatch an OptiX PD Agent round with the Tuner resource lease."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
import shlex
import tomllib
from pathlib import Path

from tuner.domains.handoff import validate_domain_brief
from domain_agents.optix.pd_baseline import load_pd_baseline
from domain_agents.optix.pd_inputs import optix_settings, prepare_benchmark


def validate_benchmark_config(config_path, expected, *, allow_concurrency=False):
    """Reject any launch that differs from Tuner's frozen AISBench settings."""
    with Path(config_path).open("rb") as stream:
        config = tomllib.load(stream)
    validate_benchmark_document(config, expected, allow_concurrency=allow_concurrency)


def validate_benchmark_document(config, expected, *, allow_concurrency=False):
    """Check a parsed launch snapshot against the generated Tuner settings."""
    command = config.get("ais_bench", {}).get("command", {})
    if command.get("models") != expected["models"] or command.get("mode") != "perf":
        raise ValueError("OptiX AISBench model or mode differs from frozen benchmark")
    if shlex.split(command.get("others", "")) != shlex.split(expected["others"]):
        raise ValueError("OptiX AISBench arguments differ from frozen benchmark")
    for section in ("vllm", "vllm_pd", "ais_bench"):
        for field in config.get(section, {}).get("target_field", []):
            key = field.get("name")
            if key == "CONCURRENCY" and allow_concurrency:
                bounds = [field.get(k) for k in ("min", "value", "max")]
                if (
                    any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in bounds)
                    or not bounds[0] <= bounds[1] <= bounds[2]
                ):
                    raise ValueError("invalid OptiX concurrency search bounds")
            elif key in {"CONCURRENCY", "REQUESTRATE"}:
                value = expected["frozen_concurrency" if key == "CONCURRENCY" else "frozen_request_rate"]
                if any(field.get(k) != value for k in ("min", "max", "value")):
                    raise ValueError(f"OptiX benchmark target {key} is not frozen")


def validate_slo_document(config, brief):
    """Check explicit Tuner latency limits (milliseconds) against OptiX seconds."""
    constraints = brief["objective"]["constraints"]
    limits = constraints.get("latency_slo") or {}
    if set(limits) - {"ttft", "tpot"}:
        raise ValueError("unsupported Tuner latency SLO axis")
    for axis in ("ttft", "tpot"):
        if axis in limits:
            limit = limits[axis] / 1000
        else:
            supplied = os.environ.get(f"TUNER_OPTIX_{axis.upper()}_SLO")
            if not supplied:
                raise ValueError(f"missing explicit {axis} SLO")
            limit = float(supplied)
        value = config.get(axis + "_slo")
        penalty = config.get(axis + "_penalty")
        invalid_slo = (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or value <= 0
            or not math.isclose(value, limit, rel_tol=1e-9, abs_tol=1e-12)
        )
        invalid_penalty = type(penalty) not in (int, float) or not math.isfinite(penalty) or penalty <= 0
        if invalid_slo or invalid_penalty:
            raise ValueError(f"OptiX {axis} SLO or penalty differs from Tuner constraints")


def validate_search_budget(config, settings, purpose):
    requested = settings["search_trials"]
    if purpose == "search" and requested is not None:
        if config.get("agent_optimizer", {}).get("max_trials") != requested:
            raise ValueError("OptiX PD search budget differs from Tuner optix.search_trials")


ROUND_RESERVE_FLOOR_S = 300.0
ROUND_RESERVE_CAP_S = 1800.0


def round_reserve(run_dir):
    """Keep room for one in-flight round plus delivery before starting another."""
    durations = []
    for path in Path(run_dir).glob("results.round-*.json"):
        try:
            trials = json.loads(path.read_text(encoding="utf-8")).get("trials") or []
        except (OSError, ValueError):
            continue
        for trial in trials:
            if not isinstance(trial, dict) or trial.get("error"):
                continue
            elapsed = trial.get("elapsed_seconds")
            if (
                isinstance(elapsed, (int, float))
                and not isinstance(elapsed, bool)
                and math.isfinite(elapsed)
                and elapsed > 0
            ):
                durations.append(float(elapsed))
    estimate = max(durations) if durations else 0.0
    return min(ROUND_RESERVE_CAP_S, max(ROUND_RESERVE_FLOOR_S, estimate))


def run_round(brief_path, run_dir, number, attempt=1, purpose="search", prepare_only=False):
    optix_python = os.environ.get("OPTIX_PYTHON")
    if optix_python and not os.path.samefile(sys.executable, optix_python):
        raise ValueError("PD round must run with OPTIX_PYTHON")
    try:
        deadline = float(os.environ["TUNER_OPTIX_DEADLINE_EPOCH"])
    except (KeyError, ValueError) as exc:
        raise ValueError("absolute Tuner lease deadline is required") from exc
    if not math.isfinite(deadline):
        raise ValueError("invalid Tuner lease deadline")

    def remaining(reserve=0.0):
        seconds = deadline - time.time()
        if seconds <= reserve:
            raise ValueError(
                "Tuner search deadline reached; "
                f"reserve {reserve:.0f}s for the in-flight round and delivery, do not start another round"
            )
        return seconds

    remaining()
    brief_path = Path(brief_path).resolve()
    brief = json.loads(brief_path.read_text(encoding="utf-8"))
    if validate_domain_brief(brief, path="brief") or brief.get("domain") != "hyperparam":
        raise ValueError("invalid hyperparam brief")
    workspace = Path(brief["process"]["workspace_dir"]).resolve()
    run_dir = Path(run_dir).resolve()
    if brief_path.parent != workspace or not run_dir.is_relative_to(workspace):
        raise ValueError("brief and run directory must be inside the domain workspace")
    reserve = round_reserve(run_dir)
    remaining(reserve)  # do not start a round that cannot finish plus deliver
    # The native entry already knows the exact run; progress is observational.
    mark = os.environ.get("TUNER_DOMAIN_REAP_MARK")
    if mark:
        from domain_agents.optix.progress import create_store

        store = create_store(brief, workspace, f"{brief['brief_id']}:{mark}")
        store.safe(lambda: store.bind_run(run_dir))
    grant_file = run_dir / "tuner-resource-grant.json"
    if grant_file.is_symlink() or not grant_file.resolve().is_relative_to(workspace):
        raise ValueError("Tuner grant path escapes the domain workspace")
    deployment = load_pd_baseline(brief)
    grant = json.dumps(
        {"grant": brief["resource_grant"], "deployment": deployment}, sort_keys=True, separators=(",", ":")
    )
    try:
        with grant_file.open("x", encoding="utf-8") as stream:
            stream.write(grant)
    except FileExistsError:
        if grant_file.read_text(encoding="utf-8") != grant:
            raise ValueError("existing Tuner grant differs from the current brief") from None
    root = Path(os.environ["MSMODELING_ROOT"]).resolve()
    script = root / ".agents" / "skills" / "optix-assistant" / "scripts" / "run_pd_round.py"
    spec = importlib.util.spec_from_file_location("tuner_optix_pd_round", script)
    if spec is None or spec.loader is None:
        raise ValueError("OptiX PD round entry is unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    invoked = []

    def runner(argv, **kwargs):
        remaining()
        args = list(argv)
        if len(args) >= 3 and args[1:3] == ["-m", "optix"]:
            if "vllm_pd" not in args or invoked:
                raise ValueError("unexpected OptiX PD launch")
            try:
                config_path = Path(args[args.index("-c") + 1]).resolve()
                benchmark = args[args.index("-b") + 1]
            except (ValueError, IndexError) as exc:
                raise ValueError("OptiX launch lacks a bound configuration or benchmark") from exc
            if not config_path.is_relative_to(workspace) or benchmark != "ais_bench":
                raise ValueError("OptiX PD launch must use workspace config and AISBench")
            settings = optix_settings(brief)
            validate_benchmark_config(
                config_path, prepare_benchmark(brief), allow_concurrency=settings["allow_concurrency_search"]
            )
            with config_path.open("rb") as stream:
                config = tomllib.load(stream)
            validate_slo_document(config, brief)
            validate_search_budget(config, settings, purpose)
            invoked.append(True)
            grant_hash = hashlib.sha256(grant.encode("utf-8")).hexdigest()
            args = [
                args[0],
                "-m",
                "domain_agents.optix.pd_guard",
                "--grant",
                str(grant_file),
                "--grant-sha256",
                grant_hash,
                *args[3:],
            ]
            env = dict(kwargs.get("env") or os.environ)
            tuner_src = str(Path(__file__).resolve().parents[2])
            env["PYTHONPATH"] = tuner_src + os.pathsep + env.get("PYTHONPATH", "")
            kwargs["env"] = env
            marker = run_dir / "tuner-pd-inflight.json"
            if marker.is_symlink():
                raise ValueError("PD launch marker cannot be a symbolic link")
            with marker.open("x", encoding="utf-8") as stream:
                json.dump({"round": number, "attempt": attempt, "purpose": purpose}, stream)
            result = subprocess.run(args, **kwargs)
            for archive in (run_dir / "pd_deployments").glob("*/deployment.json"):
                if not json.loads(archive.read_text(encoding="utf-8")).get("cleanup_confirmed"):
                    raise ValueError(f"OptiX PD cleanup is unconfirmed: {archive}")
            marker.unlink()
            return result
        return subprocess.run(args, **kwargs)

    scripts_path = str(script.parent)
    sys.path.insert(0, scripts_path)
    try:
        result = module.execute_round(
            run_dir, number, attempt=attempt, purpose=purpose, prepare_only=prepare_only, runner=runner
        )
    finally:
        sys.path.remove(scripts_path)
    if not prepare_only and not invoked:
        raise ValueError("OptiX PD executor did not invoke the guarded process")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brief", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument(
        "--purpose", choices=("bootstrap", "search", "verification_baseline", "verification_winner"), default="search"
    )
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    result = run_round(args.brief, args.run_dir, args.round, args.attempt, args.purpose, args.prepare_only)
    print(result)


if __name__ == "__main__":
    main()
