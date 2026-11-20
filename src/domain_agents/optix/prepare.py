"""Prepare a single-node OptiX run or a fixed-topology PD search."""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

from domain_agents.optix.benchmark_spec import install_named_configs
from domain_agents.optix.delivery import _flags
from tuner.domains.handoff import validate_domain_brief


def _positive_env(name: str) -> float:
    try:
        value = float(os.environ[name])
    except (KeyError, ValueError) as exc:
        raise ValueError(f"missing or invalid {name}") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return value


def _round_budget(seconds: int) -> tuple[int, int]:
    """Return configured round cap and per-round minutes, reserving cleanup time."""
    raw = os.environ.get("TUNER_OPTIX_MAX_ROUNDS", "2")
    try:
        rounds = int(raw)
    except ValueError as exc:
        raise ValueError("TUNER_OPTIX_MAX_ROUNDS must be a positive integer") from exc
    if rounds < 1:
        raise ValueError("TUNER_OPTIX_MAX_ROUNDS must be a positive integer")
    minutes = min((seconds - 300) // (rounds * 60), 1440)
    if minutes < 1:
        raise ValueError("insufficient lease time for requested OptiX rounds and cleanup")
    return rounds, minutes


def _run(args: list[str], workspace: Path, env: dict[str, str]) -> str:
    result = subprocess.run(args, cwd=workspace, env=env, text=True, capture_output=True, check=False)
    if result.returncode:
        raise ValueError(f"{Path(args[1]).name} failed: {(result.stderr or result.stdout)[-3000:]}")
    return result.stdout


def prepare(brief_path: Path) -> dict[str, Any]:
    brief = json.loads(brief_path.read_text(encoding="utf-8"))
    errors = validate_domain_brief(brief, path="brief")
    if errors or brief.get("domain") != "hyperparam":
        raise ValueError("invalid hyperparam brief: " + "; ".join(str(x) for x in errors))
    workspace = Path(brief["process"]["workspace_dir"]).resolve()
    if brief_path.resolve().parent != workspace:
        raise ValueError("brief must be inside workspace")
    if brief["baseline_reference"]["launch"].get("multi_node"):
        if os.environ.get("TUNER_OPTIX_PD_NATIVE", "1") == "1":
            from domain_agents.optix.pd_inputs import prepare_inputs

            return prepare_inputs(brief)
        from domain_agents.optix.pd_search import prepare_pd

        return prepare_pd(brief)
    nodes = brief["resource_grant"]["nodes"]
    if len(nodes) != 1:
        raise ValueError("only single-node resource grants are supported")
    cards = nodes[0]["cards"]
    if not cards or len(set(cards)) != len(cards):
        raise ValueError("invalid granted devices")
    argv = brief["baseline_reference"]["launch"]["argv"]
    flags = _flags(argv)
    model = brief["identity"]["model"]["path"]
    if argv[2] != model:
        raise ValueError("model path differs from launch")
    host, port = flags.get("host"), flags.get("port")
    if not isinstance(host, str) or str(port) not in {
        str(x) for x in brief["resource_grant"]["service_ports"].get(nodes[0]["host"], [])
    }:
        raise ValueError("service host or leased port is missing")
    try:
        tp = int(flags["tensor-parallel-size"])
        dp = int(flags.get("data-parallel-size", 1))
        mbt = int(flags["max-num-batched-tokens"])
        seqs = int(flags["max-num-seqs"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("missing baseline TP or batching values") from exc
    if tp * dp != len(cards) or mbt < 1 or seqs < 1:
        raise ValueError("unsupported TP/DP topology or batching")
    for key in ("pipeline-parallel-size", "prefill-context-parallel-size"):
        if key in flags and str(flags[key]) != "1":
            raise ValueError(f"unsupported topology flag {key}")
    constraints = brief["objective"]["constraints"]
    unsupported = set(constraints["forbidden_changes"]) - {"tp_degree"}
    if unsupported or constraints["no_regression_axes"]:
        raise ValueError("unsupported forbidden changes or no-regression axes; cannot preserve constraints")
    ttft, tpot = _positive_env("TUNER_OPTIX_TTFT_SLO"), _positive_env("TUNER_OPTIX_TPOT_SLO")
    try:
        seconds = int(os.environ["TUNER_DOMAIN_E2E_TIMEOUT_S"])
    except (KeyError, ValueError) as exc:
        raise ValueError("missing lease self-stop budget") from exc
    if seconds <= 300:
        raise ValueError("insufficient lease time for safe cleanup")
    max_rounds, minutes = _round_budget(seconds)
    root = Path(os.environ["MSMODELING_ROOT"]).resolve()
    python = os.environ["OPTIX_PYTHON"]
    deploy = Path(os.environ["OPTIX_DEPLOY_PATH"]).resolve()
    scripts = root / ".agents/skills/optix-assistant/scripts"
    config = workspace / "optix-config.toml"
    if config.exists():
        raise ValueError("existing optix config: refusing to overwrite or reuse a previous attempt")
    spec_path = Path(brief["measurement_protocol"]["bench_protocol"]["spec_file"]["path"]).resolve()
    allowed = {Path(p).resolve() for p in brief["process"]["read_only_paths"]}
    if spec_path not in allowed:
        raise ValueError("benchmark spec not authorized for reading")
    raw = spec_path.read_bytes()
    config_root = workspace / "configs"
    for name in ("models", "datasets"):
        (config_root / name).mkdir(parents=True, exist_ok=True)
    bench = install_named_configs(brief, raw, config_root)
    fixed = dict(flags)
    for name in ("host", "port", "served-model-name", "tensor-parallel-size", "max-num-batched-tokens", "max-num-seqs"):
        fixed.pop(name, None)
    fixed.setdefault("data-parallel-size", str(dp))
    if "profiler-config" in fixed:
        profile = json.loads(fixed["profiler-config"])
        if not isinstance(profile, dict):
            raise ValueError("unsupported profiler configuration")
        if "torch_profiler_dir" in profile:
            profile["torch_profiler_dir"] = str(workspace / "profiling")
        fixed["profiler-config"] = json.dumps(profile, separators=(",", ":"))
    tokens: list[str] = []
    for name, value in fixed.items():
        tokens.append("--" + name)
        if value is not True:
            tokens.append(str(value))
    shutil.copyfile(root / "optix/config.toml", config)
    env = dict(
        os.environ,
        OPTIX_DEPLOY_PATH=str(deploy),
        ASCEND_RT_VISIBLE_DEVICES=",".join(str(c) for c in cards),
        PATH=str(deploy / "bin") + os.pathsep + os.environ.get("PATH", ""),
    )
    writer = [python, str(scripts / "config_writer.py"), "--config", str(config)]
    for item in (
        f"vllm.command.model={model}",
        f"vllm.command.served_model_name={flags.get('served-model-name') or brief['identity']['model']['name']}",
        f"vllm.command.host={host}",
        f"vllm.command.port={port}",
        f"ais_bench.command.models={bench['models']}",
        "ais_bench.command.mode=perf",
    ):
        writer += ["--set", item]
    writer += ["--set-others", "vllm=" + shlex.join(tokens), "--set-others", "ais_bench=" + bench["others"]]
    # Carry only explicitly given service env values; the lease overrides device visibility.
    service_env = dict(brief["baseline_reference"]["launch"].get("env") or {})
    service_env["ASCEND_RT_VISIBLE_DEVICES"] = env["ASCEND_RT_VISIBLE_DEVICES"]
    for name, value in service_env.items():
        if not isinstance(value, str) or not name.isidentifier():
            raise ValueError(f"unsupported service env: {name}")
        writer += ["--set", f"vllm.env.{name}={value}"]
    for name, pos, dtype, low, high, value in (
        (
            "CONCURRENCY",
            "env",
            "int",
            bench["frozen_concurrency"],
            bench["frozen_concurrency"],
            bench["frozen_concurrency"],
        ),
        (
            "REQUESTRATE",
            "env",
            "float",
            bench["frozen_request_rate"],
            bench["frozen_request_rate"],
            bench["frozen_request_rate"],
        ),
        ("MAX_NUM_BATCHED_TOKENS", "run", "int", mbt, mbt * 2, mbt),
        ("MAX_NUM_SEQS", "run", "int", seqs, seqs * 2, seqs),
    ):
        writer += [
            "--target-field",
            "engine=vllm",
            f"name={name}",
            f"config_position={pos}",
            f"dtype={dtype}",
            f"min={low}",
            f"max={high}",
            f"value={value}",
        ]
    writer += [
        "--target-field",
        "engine=vllm",
        "name=tp",
        "config_position=run",
        "dtype=enum",
        f"value={tp}",
        f"dtype_param=[{tp}]",
    ]
    _run(writer, workspace, env)
    preflight = [
        python,
        str(scripts / "config_preflight.py"),
        "--config",
        str(config),
        "--engine",
        "vllm",
        "--benchmark",
        "ais_bench",
    ]
    _run(
        preflight
        + [
            "--ttft-slo",
            str(ttft),
            "--tpot-slo",
            str(tpot),
            "--set-agent-mode",
            "--set-max-rounds",
            str(max_rounds),
            "--set-max-trials",
            "2",
            "--set-time-limit-minutes",
            str(minutes),
        ],
        workspace,
        env,
    )
    config_data = tomllib.loads(config.read_text(encoding="utf-8"))
    run_id = config_data["agent_optimizer"]["run_id"]
    run_dir = workspace / ".agent_optimizer" / "runs" / run_id
    perf = json.loads(raw)["perf"]
    collect = [
        python,
        str(scripts / "collect_context.py"),
        "--run-dir",
        str(run_dir),
        "--run-id",
        run_id,
        "--engine",
        "vllm",
        "--benchmark",
        "ais_bench",
        "--model-name",
        str(flags.get("served-model-name") or brief["identity"]["model"]["name"]),
        "--model-path",
        model,
        "--world-size",
        str(len(cards)),
        "--input-len",
        str(perf["input_tokens"]),
        "--output-len",
        str(perf["output_tokens"]),
        "--concurrency",
        str(perf["concurrency"]),
        "--num-requests",
        str(perf["formal_requests"]),
        "--config-toml",
        str(config),
        "--max-rounds",
        str(max_rounds),
        "--max-trials",
        "2",
        "--time-limit-minutes",
        str(minutes),
    ]
    _run(collect, workspace, env)
    _run(
        preflight + ["--world-size", str(len(cards)), "--check-only", "--context", str(run_dir / "context.json")],
        workspace,
        env,
    )
    return {
        "config": str(config),
        "run_dir": str(run_dir),
        "run_id": run_id,
        "benchmark": bench,
        "ttft_slo": ttft,
        "tpot_slo": tpot,
        "debug_assumptions": "SLO values supplied via TUNER_OPTIX environment",
        "max_rounds": max_rounds,
        "per_round_time_limit_minutes": minutes,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brief", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = prepare(args.brief)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"OptiX preparation failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
