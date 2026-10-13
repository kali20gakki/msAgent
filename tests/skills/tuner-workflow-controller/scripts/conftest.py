"""P0 判定库测试的共用 fixture 与工具。

产物目录树由代码生成（不手摆文件）——schema 变更只需改此处一处。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
LEGACY_SCRIPT = Path(__file__).parent / "legacy_eval.py"
SHELL_SCRIPT = (
    REPO_ROOT
    / "skills"
    / "tuner"
    / "tuner-workflow-controller"
    / "scripts"
    / "tuner_workflow_eval.py"
)


def make_round(
    round_no: int,
    *,
    gain_last: float = 3.0,
    gain_baseline: float | None = None,
    throughput: float = 103.0,
    precision_pass: bool = True,
    service_stable: bool = True,
    status: str = "active",
    action: str | None = "keep",
    candidates_remaining: Any = 3,
    comparable: bool | None = None,
    effective_commit: str | None = None,
    **extra: Any,
) -> dict:
    """构造一份合法的 round-N.json 内容。"""
    e2e: dict[str, Any] = {
        "throughput_median": throughput,
        "gain_vs_baseline_pct": gain_baseline
        if gain_baseline is not None
        else gain_last,
        "gain_vs_last_effective_pct": gain_last,
        "precision_pass": precision_pass,
        "service_stable": service_stable,
    }
    if comparable is not None:
        e2e["comparable"] = comparable

    data: dict[str, Any] = {
        "round": round_no,
        "selected_op": f"op_{round_no}",
        "e2e": e2e,
        "action": action,
        "status": status,
        "candidates_remaining": candidates_remaining,
    }
    if effective_commit is not None:
        data["effective_commit"] = effective_commit
    data.update(extra)
    return data


def make_baseline(
    *,
    throughput: float = 100.0,
    base_commit: str = "c0",
    user_goal: dict | None = None,
    **extra: Any,
) -> dict:
    """构造一份合法的 baseline.json 内容。"""
    data: dict[str, Any] = {
        "model": "demo-model",
        "base_commit": base_commit,
        "throughput_median": throughput,
        "bench_lock": {
            "seed": 0,
            "temperature": 0,
            "num_prompts": 64,
            "input_len": 128,
            "output_len": 128,
            "max_concurrency": 16,
        },
        "golden_baseline_consistency": 0.97,
        "user_goal": user_goal if user_goal is not None else {},
    }
    data.update(extra)
    return data


@pytest.fixture
def make_run(tmp_path: Path):
    """构造 ``tuner-<model>-<ts>/`` 产物目录树。

    ``rounds`` 为 ``{轮号: round 内容 | None}``；值为 ``None`` 表示该轮目录存在
    但 JSON 损坏（写入非法内容）。
    """

    def _make(
        rounds: dict[int, dict | None] | None = None,
        *,
        baseline: dict | None | str = "default",
        name: str = "tuner-demo-20260101T000000",
    ) -> Path:
        root = tmp_path / name
        (root / "baseline").mkdir(parents=True)

        if baseline == "default":
            baseline = make_baseline()
        if baseline is not None:
            (root / "baseline" / "baseline.json").write_text(
                json.dumps(baseline, ensure_ascii=False, indent=2), encoding="utf-8"
            )

        for round_no, payload in (rounds or {}).items():
            round_dir = root / f"round-{round_no}"
            round_dir.mkdir()
            target = round_dir / f"round-{round_no}.json"
            if payload is None:
                target.write_text("{ broken json ...", encoding="utf-8")
            else:
                target.write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
                )
        return root

    return _make


def _subprocess_env() -> dict[str, str]:
    """子进程执行壳子时注入 ``src``——与 pyproject 的 ``pythonpath = [".", "src"]`` 等效。

    壳子以标准方式 ``from msagent.tuner_orchestrator... import``（与 ``tests/ut``
    下各测试一致）；未安装 msagent 的开发环境需要此注入，已安装时该路径无害。
    """
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    src = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = f"{src}{os.pathsep}{existing}" if existing else src
    return env


def run_script(
    script: Path, root: Path, *args: str, cwd: Path | None = None
) -> tuple[int, dict]:
    """以子进程执行脚本，返回 ``(退出码, stdout 解析出的 JSON)``。"""
    proc = subprocess.run(
        [sys.executable, str(script), "--root", str(root), *args],
        check=False,
        capture_output=True,
        text=True,
        cwd=str(cwd) if cwd else None,
        env=_subprocess_env(),
        timeout=120,
    )
    payload: dict = {}
    stdout = proc.stdout.strip()
    if stdout:
        try:
            payload = json.loads(stdout)
        except json.JSONDecodeError:
            payload = {"_unparsed_stdout": stdout, "_stderr": proc.stderr}
    else:
        payload = {"_stderr": proc.stderr}
    return proc.returncode, payload


def run_legacy(root: Path, *args: str) -> tuple[int, dict]:
    """运行**冻结的旧实现**（差分基准，永不修改）。"""
    return run_script(LEGACY_SCRIPT, root, *args)


def run_shell(root: Path, *args: str, cwd: Path | None = None) -> tuple[int, dict]:
    """运行改写后的 CLI 壳子。"""
    return run_script(SHELL_SCRIPT, root, *args, cwd=cwd)
