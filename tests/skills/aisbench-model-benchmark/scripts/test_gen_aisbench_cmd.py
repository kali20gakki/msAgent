#!/usr/bin/env python3
"""gen_aisbench_cmd.py 三模式渲染测试（自 kernel 角色件迁来）。

kernel 租期内的整网性能已改走 aisbench 包 ascend-llm-eval；本脚本的现役
消费者是脊柱 PRELUDE 量具链（env.resolve/bench.golden/bench.perf/profiling
供载经 ScriptRunner 调它）。渲染面（golden/perf/pressure 三模式产出合法
Python 配置、端口/种子/并发等参数正确落位）仍需真脚本钉住——执行器测试
用 FakeScripts，不触真实渲染。
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

SCRIPT = (
    Path(__file__).resolve().parents[4]
    / "src"
    / "domain_agents"
    / "common"
    / "skills"
    / "tuner"
    / "aisbench-model-benchmark"
    / "scripts"
    / "gen_aisbench_cmd.py"
)
DATASET = SCRIPT.parent.parent / "assets" / "golden_prompts.example.jsonl"


def _run(tmp_path: Path, mode: str) -> str:
    out = tmp_path / mode
    args = [
        sys.executable, str(SCRIPT),
        "--mode", mode, "--model-name", "fixture-model", "--host", "127.0.0.1",
        "--port", "8123", "--seed", "17", "--work-dir", str(out),
    ]
    if mode == "golden":
        args += ["--custom-dataset-path", str(DATASET), "--batch-size", "2"]
    else:
        model = tmp_path / "model"
        model.mkdir(exist_ok=True)
        (model / "tokenizer_config.json").write_text("{}", encoding="utf-8")
        args += ["--model-path", str(model), "--num-prompts", "32", "--batch-size", "4"]
    if mode == "pressure":
        args += ["--pressure-time", "90"]
    result = subprocess.run(args, capture_output=True, text=True, encoding="utf-8",
                            env={**os.environ, "PYTHONUTF8": "1"}, timeout=60)
    assert result.returncode == 0, result.stderr
    assert "dry-run" in result.stdout
    return (out / f"aisbench_{mode}_config.py").read_text(encoding="utf-8")


def test_golden_mode_renders(tmp_path: Path):
    rendered = _run(tmp_path, "golden")
    ast.parse(rendered)
    assert 'models[0]["host_port"] = 8123' in rendered
    assert "seed=17" in rendered
    assert 'models[0]["batch_size"] = 2' in rendered


def test_perf_mode_renders(tmp_path: Path):
    rendered = _run(tmp_path, "perf")
    ast.parse(rendered)
    assert 'models[0]["host_port"] = 8123' in rendered
    assert "seed=17" in rendered


def test_pressure_mode_renders(tmp_path: Path):
    rendered = _run(tmp_path, "pressure")
    ast.parse(rendered)
    assert 'models[0]["host_port"] = 8123' in rendered
    assert "seed=17" in rendered
