#!/usr/bin/env python3
"""生产分支门禁用例：带 run_id 的真实载荷（不是只测 observation 分支）。

覆盖：goal_ok / quant_ok / summary_gate / escalate_gate。
env_quant_ok、strategy_ok 依赖 msmodelslim CLI/包，在本机单测里跳过。
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import unittest
import uuid
from pathlib import Path

FLOW = Path(__file__).resolve().parents[1] / "src"
GATES = FLOW / "gates"


def run_gate(name: str, payload: dict) -> dict:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.run(
        [sys.executable, str(GATES / name)],
        input=json.dumps(payload, ensure_ascii=False),
        text=True,
        capture_output=True,
        cwd=str(GATES),
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    line = (proc.stdout or "").strip().splitlines()[-1] if proc.stdout.strip() else "{}"
    try:
        return json.loads(line)
    except json.JSONDecodeError:
        raise AssertionError(f"gate {name} 输出不是 JSON：stdout={proc.stdout!r} stderr={proc.stderr!r}") from None


def payload(work: Path, goal: dict | None = None, **extra) -> dict:
    ctx = {"workdir": str(work)}
    if goal:
        ctx["states"] = {"GOAL": goal}
    p = {"run_id": "t1", "state": {"context": ctx}, "verdict": {}, "budget": {"rounds": 5, "summary_retries": 2}}
    p.update(extra)
    return p


class GateProdTest(unittest.TestCase):
    def setUp(self) -> None:
        self.work = (Path(".tmp") / f"gate-test-{uuid.uuid4().hex}").resolve()
        self.work.mkdir(parents=True)
        self.model = self.work / "model"
        self.model.mkdir()

    def tearDown(self) -> None:
        shutil.rmtree(self.work, ignore_errors=True)

    def goal_obs(self, save_path: str) -> dict:
        return {
            "status": "ok",
            "model_path": str(self.model),
            "model_type": "test",
            "save_path": save_path,
            "device_type": "cpu",
            "device_indices": [],
            "accuracy_requirement": {"per_dataset": {"gsm8k": {"max_loss": 1.0}}},
            "fp_baseline": {"datasets": {"gsm8k": {"score": 50.0}}},
        }

    def test_goal_rejects_save_path_outside_workdir(self) -> None:
        out = run_gate(
            "goal_ok.py", payload(self.work, observation=self.goal_obs(str(self.work.parent / "outside/quantized")))
        )
        self.assertFalse(out["pass"], out)

    def test_goal_accepts_relative_save_path(self) -> None:
        out = run_gate("goal_ok.py", payload(self.work, observation=self.goal_obs("round_1/quantized")))
        self.assertTrue(out["pass"], out)

    def test_quant_rejects_yaml_only(self) -> None:
        q = self.work / "round_1/quantized"
        q.mkdir(parents=True)
        (q / "best_practice.yaml").write_text("x", encoding="utf-8")
        log = self.work / "logs/round_1-quant.log"
        log.parent.mkdir(parents=True)
        log.write_text("[quantize] exit_code=0\n", encoding="utf-8")
        obs = {"status": "ok", "log_path": "logs/round_1-quant.log", "quantized_path": "round_1/quantized"}
        out = run_gate("quant_ok.py", payload(self.work, observation=obs))
        self.assertFalse(out["pass"], out)

    def test_quant_accepts_real_shape(self) -> None:
        q = self.work / "round_1/quantized"
        q.mkdir(parents=True)
        (q / "config.json").write_text("{}", encoding="utf-8")
        with (q / "model-00001.safetensors").open("wb") as f:
            f.seek(65 * 1024 * 1024)
            f.write(b"0")
        log = self.work / "logs/round_1-quant.log"
        log.parent.mkdir(parents=True)
        log.write_text("[quantize] exit_code=0\n", encoding="utf-8")
        obs = {"status": "ok", "log_path": "logs/round_1-quant.log", "quantized_path": "round_1/quantized"}
        out = run_gate("quant_ok.py", payload(self.work, observation=obs))
        self.assertTrue(out["pass"], out)

    def write_summary(self, satisfied: bool, conclusion: str = "pass") -> None:
        import hashlib

        def sha(path: Path) -> str:
            return hashlib.sha256(path.read_bytes()).hexdigest()

        def touch(rel: str, text: str = "{}") -> Path:
            p = self.work / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8")
            return p

        self.goal_ctx = {
            "model_path": str(self.model),
            "model_type": "test",
            "save_path": "round_1/quantized",
            "device_type": "cpu",
            "device_indices": [],
            "accuracy_requirement": {"per_dataset": {"gsm8k": {"max_loss": 1.0}}},
            "fp_baseline": {"datasets": {"gsm8k": {"score": 50.0}}},
        }
        env = touch("env_quant.json", '{"status": "ok"}')
        fp = touch(
            "fp_baseline.json",
            json.dumps(
                {
                    "model_kind": "fp",
                    "model_path": str(self.model),
                    "datasets": {
                        "gsm8k": {
                            "score": 50.0,
                            "config_digest": "x",
                            "evidence": {"path": "eval/fp_gsm8k.txt", "sha256": "x"},
                        }
                    },
                }
            ),
        )
        touch("eval/fp_gsm8k.txt", "fp")
        touch("eval/gsm8k.txt", "eval")
        cfg = touch("round_1/quant_config.yaml", "apiversion: modelslim_v1\n")
        strategy_file = touch("round_1/strategy.json", json.dumps({"round": 1, "decision": "d"}))
        adapt = touch("round_1/adapt_result.json", json.dumps({"status": "ok"}))
        manifest = touch("round_1/quant_manifest.json", json.dumps({"files": []}))
        touch("round_1/quantized/config.json", "{}")
        log = touch("logs/round_1-quant.log", "[quantize] exit_code=0\n")
        ev = touch(
            "round_1/eval_result.json",
            json.dumps(
                {
                    "runtime_load": {"ok": True},
                    "datasets": {
                        "gsm8k": {
                            "score": 51 if satisfied else 48,
                            "config_digest": "x",
                            "evidence": {"path": "eval/gsm8k.txt", "sha256": "x"},
                        }
                    },
                }
            ),
        )

        (self.work / "review_report.md").write_text(
            f"# report\n\n结论: {conclusion}\n见 review_index.md\n", encoding="utf-8"
        )

        def row(cat: str, rnd: str, rel: str, path_obj: Path | None) -> str:
            if path_obj is None:
                return f"| {cat} | {rnd} | {rel} | - | - | {rnd} |"
            return f"| {cat} | {rnd} | {rel} | {sha(path_obj)} | {path_obj.stat().st_size} | {rnd} |"

        rows = [
            "| category | round | path | sha256 | size | audit_ref |",
            "|---|---|---|---|---|---:|",
            "| goal | - | context.states.GOAL | - | - | GOAL |",
            row("env", "-", "env_quant.json", env),
            row("fp", "-", "fp_baseline.json", fp),
            "| category | round | path | sha256 | size | audit_ref |",
            "|---|---|---|---|---|---:|",
            row("rounds/strategy", "1", "round_1/strategy.json", strategy_file),
            row("rounds/quant-config", "1", "round_1/quant_config.yaml", cfg),
            row("adapt", "1", "round_1/adapt_result.json", adapt),
            row("quant", "1", "round_1/quantized/", None),
            row("quant/manifest", "1", "round_1/quant_manifest.json", manifest),
            row("quant/log", "1", "logs/round_1-quant.log", log),
            row("eval", "1", "round_1/eval_result.json", ev),
        ]
        (self.work / "review_index.md").write_text("\n".join(rows) + "\n", encoding="utf-8")

    def test_summary_ignores_stale_verdict(self) -> None:
        self.write_summary(True, "pass")
        out = run_gate(
            "summary_gate.py",
            payload(
                self.work,
                goal=self.goal_ctx,
                observation={"status": "ok"},
                verdict={"run_outcome": "fail", "gate_pass": True},
            ),
        )
        self.assertTrue(out["pass"], out)

    def test_summary_fail_edge_only_on_real_failure(self) -> None:
        self.write_summary(True, "pass")
        out = run_gate(
            "summary_gate.py",
            payload(self.work, goal=self.goal_ctx, observation={"status": "ok"}, gate={"mode": "fail"}, verdict={}),
        )
        self.assertFalse(out["pass"], out)
        self.write_summary(False, "fail")
        out = run_gate(
            "summary_gate.py",
            payload(self.work, goal=self.goal_ctx, observation={"status": "ok"}, gate={"mode": "fail"}, verdict={}),
        )
        self.assertTrue(out["pass"], out)

    def test_ctx_evaluate_requires_evidence_path_matching_deliverable(self) -> None:
        rd = self.work / "round_1"
        rd.mkdir()
        (rd / "eval_result.json").write_text(
            json.dumps(
                {
                    "datasets": {
                        "gsm8k": {
                            "score": 50.0,
                            "config_digest": "x",
                            "evidence": {"path": "eval/gsm8k.txt", "sha256": "abc"},
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        good = {
            "status": "ok",
            "round": 1,
            "eval": {
                "datasets": {
                    "gsm8k": {
                        "score": 50.0,
                        "config_digest": "x",
                        "evidence": {"path": "eval/gsm8k.txt", "sha256": "abc", "size_bytes": 4},
                    }
                }
            },
        }
        out = run_gate("context_check.py", payload(self.work, observation=good, gate={"state_kind": "EVALUATE"}))
        self.assertTrue(out["pass"], out)
        bad = json.loads(json.dumps(good))
        bad["eval"]["datasets"]["gsm8k"]["evidence"]["path"] = "eval/other.txt"
        out = run_gate("context_check.py", payload(self.work, observation=bad, gate={"state_kind": "EVALUATE"}))
        self.assertFalse(out["pass"], out)

    def test_summary_ready_reads_evidence_from_observation(self) -> None:
        goal = self.goal_obs("round_1/quantized")
        projection = {
            "round": 1,
            "eval": {
                "datasets": {
                    "gsm8k": {
                        "score": 50.0,
                        "config_digest": "x",
                        "evidence": {"path": "eval/gsm8k.txt"},
                    }
                }
            },
        }
        body = payload(self.work)
        body["state"]["context"]["states"] = {"GOAL": goal, "EVALUATE": projection}
        out = run_gate("summary_ready.py", body)
        self.assertTrue(out["pass"], out)
        projection["eval"]["datasets"]["gsm8k"].pop("evidence")
        out = run_gate("summary_ready.py", body)
        self.assertFalse(out["pass"], out)
        self.assertIn("evidence", out["reason"])

    def test_escalate_allows_resume_quantize_after_oom(self) -> None:
        (self.work / "exception_decision.json").write_text(
            json.dumps(
                {
                    "state_failure": "resource_exhausted",
                    "decision": "resume",
                    "resume_to": "QUANTIZE",
                    "reason": "free card",
                }
            ),
            encoding="utf-8",
        )
        out = run_gate(
            "escalate_gate.py",
            payload(self.work, observation={"status": "ok"}, gate={"mode": "resume", "target": "QUANTIZE"}),
        )
        self.assertTrue(out["pass"], out)


if __name__ == "__main__":
    unittest.main()
