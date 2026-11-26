"""Translate frozen Tuner perf specs to the existing Tuner AISBench generator.

This module prepares arguments only. It does not execute a benchmark or establish
that OptiX can consume the resulting AISBench configuration.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import shlex
from pathlib import Path
from typing import Any


def perf_args(brief: dict[str, Any], raw: bytes) -> list[str]:
    protocol = brief["measurement_protocol"]["bench_protocol"]
    if protocol.get("tool") != "aisbench" or "spec_file" not in protocol:
        raise ValueError("expected frozen AISBench spec reference")
    if hashlib.sha256(raw).hexdigest() != protocol["spec_file"]["sha256"].lower():
        raise ValueError("benchmark spec sha256 mismatch")
    spec = json.loads(raw)
    if spec.get("schema_version") != "1.0" or spec.get("tool") != "aisbench":
        raise ValueError("unsupported benchmark spec version or tool")
    if spec.get("tool_version") != protocol.get("tool_version"):
        raise ValueError("AISBench version mismatch")
    perf = spec["perf"]
    supported = {
        "mode",
        "input_tokens",
        "output_tokens",
        "shared_prefix_ratio",
        "concurrency",
        "formal_requests",
        "request_rate",
        "num_warmups",
        "steady_state",
        "temperature",
        "seed",
        "ignore_eos",
        "reset_cache",
        "timeout_seconds",
    }
    unknown = set(perf) - supported
    if unknown:
        raise ValueError(f"unsupported perf fields: {sorted(unknown)}")
    if perf.get("mode") != "perf" or perf.get("steady_state") is not True or perf.get("ignore_eos") is not True:
        raise ValueError("unsupported perf mode or statistics/generation semantics")
    if perf.get("shared_prefix_ratio") != 0 or perf.get("reset_cache") is not False:
        raise ValueError("shared prefix or cache reset is not supported by this generator")
    if perf.get("timeout_seconds") is not None:
        raise ValueError("timeout_seconds requires execution-layer timeout mapping")
    workload = brief["workload"]
    keys = (
        ("input_tokens", "isl", "input-len"),
        ("output_tokens", "osl", "output-len"),
        ("concurrency", "conc", "batch-size"),
    )
    args: list[str] = []
    for key, wk, flag in keys:
        value = perf[key]
        if (not isinstance(value, int) or isinstance(value, bool)) or value <= 0 or value != workload[wk]:
            raise ValueError(f"invalid or mismatched {key}/{wk}")
        args.extend((f"--{flag}", str(value)))
    for key, flag in (
        ("formal_requests", "num-prompts"),
        ("request_rate", "request-rate"),
        ("temperature", "temperature"),
        ("seed", "seed"),
        ("num_warmups", "num-warmups"),
    ):
        value = perf.get(key)
        if value is None:
            if key == "num_warmups":
                continue
            raise ValueError(f"missing {key}")
        if (not isinstance(value, (int, float)) or isinstance(value, bool)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid {key}")
        if key in ("formal_requests", "seed", "num_warmups") and (
            not isinstance(value, int) or isinstance(value, bool)
        ):
            raise ValueError(f"{key} must be integer")
        if key == "formal_requests" and value == 0:
            raise ValueError("formal_requests must be positive")
        args.extend((f"--{flag}", str(value)))
    return args


def render_named_configs(brief: dict[str, Any], raw: bytes) -> dict[str, str]:
    """Build isolated AISBench named config contents from a verified frozen perf spec.

    The caller chooses safe unique names/paths inside a dedicated AISBench environment.
    This does not install or execute files and does not establish E2E equivalence.
    """
    perf_args(brief, raw)  # fail closed on unknown or unsupported semantics
    perf = json.loads(raw)["perf"]
    model = brief["identity"]["model"]
    launch = brief["baseline_reference"]["effective_config"]["serving_flags"]
    name = launch.get("served-model-name") or model.get("name")
    path = model.get("path")
    host = launch.get("host")
    port = launch.get("port")
    if not all(isinstance(x, str) and x for x in (name, path, host)):
        raise ValueError("missing service name, model path, or host")
    try:
        port = int(port)
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid service port") from exc
    if not 1 <= port <= 65535:
        raise ValueError("invalid service port")
    model_config = f'''from mmengine.config import read_base
with read_base():
    from ais_bench.benchmark.configs.models.vllm_api.vllm_api_stream_chat import models
models[0].update(dict(
    model={name!r}, path={path!r}, host_ip={host!r}, host_port={port},
    max_out_len={perf["output_tokens"]}, batch_size = {perf["concurrency"]},
    request_rate = {perf["request_rate"]},
    generation_kwargs=dict(temperature={perf["temperature"]}, seed={perf["seed"]}, ignore_eos=True),
))
'''
    dataset_config = f'''from mmengine.config import read_base
with read_base():
    from ais_bench.benchmark.configs.datasets.synthetic.synthetic_gen_string import synthetic_datasets
synthetic_config = {{"Type": "string", "RequestCount": {perf["formal_requests"]},
    "StringConfig": {{
        "Input": {{"Method": "uniform", "Params": {{"MinValue": {perf["input_tokens"]}, "MaxValue": {perf["input_tokens"]}}}}},
        "Output": {{"Method": "uniform", "Params": {{"MinValue": {perf["output_tokens"]}, "MaxValue": {perf["output_tokens"]}}}}},
    }}}}
for _ds in synthetic_datasets:
    _ds["config"] = synthetic_config
datasets = synthetic_datasets
'''
    compile(model_config, "model.py", "exec")
    compile(dataset_config, "dataset.py", "exec")
    return {"model": model_config, "dataset": dataset_config}


def _same_config(expected: str, actual: str, *, allow_concurrency: bool = False) -> bool:
    """Accept only syntactic zero-number normalization, never execute config code."""

    class NormalizeZero(ast.NodeTransformer):
        def visit_keyword(self, node: ast.keyword) -> ast.keyword:
            node = self.generic_visit(node)
            if allow_concurrency and node.arg == "batch_size":
                if (
                    not isinstance(node.value, ast.Constant)
                    or isinstance(node.value.value, bool)
                    or not isinstance(node.value.value, int)
                    or node.value.value < 1
                ):
                    raise ValueError("batch_size must be a positive integer")
                node.value = ast.copy_location(ast.Constant(value=1), node.value)
            return node

        def visit_Constant(self, node: ast.Constant) -> ast.Constant:
            if isinstance(node.value, float) and node.value == 0.0:
                node.value = 0
            return node

    try:
        left = NormalizeZero().visit(ast.parse(expected))
        right = NormalizeZero().visit(ast.parse(actual))
    except (SyntaxError, ValueError):
        return False
    return ast.dump(left, include_attributes=False) == ast.dump(right, include_attributes=False)


def install_named_configs(
    brief: dict[str, Any], raw: bytes, config_root: Path, *, allow_concurrency: bool = False
) -> dict[str, Any]:
    """Install immutable, fingerprinted config files in a dedicated AISBench tree."""
    rendered = render_named_configs(brief, raw)
    fingerprint = hashlib.sha256((rendered["model"] + "\0" + rendered["dataset"]).encode()).hexdigest()[:16]
    name = f"tuner_optix_{fingerprint}"
    for kind, directory in (("model", "models"), ("dataset", "datasets")):
        target_dir = config_root / directory
        if not target_dir.is_dir():
            raise ValueError(f"AISBench config directory missing: {target_dir}")
        target = target_dir / f"{name}.py"
        data = rendered[kind].encode("utf-8")
        if target.is_symlink():
            raise ValueError(f"config path is a symlink: {target}")
        try:
            with target.open("xb") as stream:
                stream.write(data)
        except FileExistsError:
            try:
                existing = target.read_text(encoding="utf-8")
            except (UnicodeError, OSError) as exc:
                raise ValueError(f"existing config differs: {target}") from exc
            if not _same_config(rendered[kind], existing, allow_concurrency=allow_concurrency and kind == "model"):
                raise ValueError(f"existing config differs: {target}") from None
    perf = json.loads(raw)["perf"]
    others = [
        "--datasets",
        name,
        "--summarizer",
        "stable_stage",
        "--num-prompts",
        str(perf["formal_requests"]),
        "--config-dir",
        str(config_root.resolve()),
    ]
    if perf["num_warmups"] is not None:
        others.extend(["--num-warmups", str(perf["num_warmups"])])
    return {
        "models": name,
        "mode": "perf",
        "others": shlex.join(others),
        "frozen_concurrency": perf["concurrency"],
        "frozen_request_rate": perf["request_rate"],
    }


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Prepare isolated AISBench configs from Tuner's frozen spec")
    parser.add_argument("--brief", type=Path, required=True)
    parser.add_argument("--config-root", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        brief = json.loads(args.brief.read_text(encoding="utf-8"))
        if brief.get("domain") != "hyperparam":
            raise ValueError("expected hyperparam brief")
        ref = brief["measurement_protocol"]["bench_protocol"]["spec_file"]["path"]
        authorized = {str(Path(p).resolve()) for p in brief["process"]["read_only_paths"]}
        if str(Path(ref).resolve()) not in authorized:
            raise ValueError("benchmark spec path is not in read_only_paths")
        result = install_named_configs(brief, Path(ref).read_bytes(), args.config_root.resolve())
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"benchmark preparation failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
