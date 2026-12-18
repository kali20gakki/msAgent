#!/usr/bin/env python3
"""context 门禁：校验"这一条观测能不能进 context"。

由 graph.json 里 `states.<STATE>.context_gate` 指定，引擎在**记录观测时**调用
（手工 submit 不过就拒收；脚本动作不过就降级成失败观测）。

两层检查：
1. 结构：后续状态要用的字段必须在、类型必须对（任何情况下都查）；
2. 一致性：与**本状态自己的产物**对账（`goal.json` / `fp_baseline.json` /
   `quant_config.yaml` / `eval_result.json`）——产物仍是真源，context 里放的是它的投影。
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

SHA_RE = re.compile(r"^[0-9a-f]{64}$")

# observation 会被整份投影进 context.states[<STATE>]，所以每个状态都要限定能填什么；
# 名字不在表里的字段一律拒收，避免把状态私有细节塞进跨状态事实总线。
ENVELOPE = {"status", "state_failure", "evidence"}
ALLOWED = {
    "GOAL": ENVELOPE
    | {
        "model_path",
        "model_type",
        "save_path",
        "device_type",
        "device_indices",
        "accuracy_requirement",
        "quant_spec",
        "fp_baseline",
    },
    "FP_EVAL": ENVELOPE | {"fp_baseline_path", "baseline"},
    "STRATEGY": ENVELOPE
    | {"round", "quant_config_path", "strategy_path", "continue_tuning", "continue_reason", "quant_config_sha256"},
    "EVALUATE": ENVELOPE | {"round", "eval_result_path", "eval"},
}


def _emit(passed: bool, reason: str) -> int:
    print(json.dumps({"pass": passed, "reason": reason, "verdict": {"gate_pass": passed}}, ensure_ascii=False))
    return 0


def _num(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:  # noqa: BLE001
        return None


def _check_goal(obs: dict, work: Path | None) -> list[str]:
    errs: list[str] = []
    gs = obs
    for key, typ in (
        ("model_path", str),
        ("save_path", str),
        ("device_type", str),
        ("device_indices", list),
        ("accuracy_requirement", dict),
    ):
        if key not in gs:
            errs.append(f"observation 缺 {key}（后续状态要从 context 读目标事实）")
        elif not isinstance(gs[key], typ):
            errs.append(f"{key} 类型应为 {typ.__name__}")
    req = gs.get("accuracy_requirement") or {}
    per = (req.get("per_dataset") or {}) if isinstance(req, dict) else {}
    if isinstance(req, dict):
        for stale in ("mode", "target"):
            if stale in req:
                errs.append(f"accuracy_requirement 不该再有 {stale}（只按数据集给 max_loss）")
    if not isinstance(per, dict) or not per:
        errs.append("accuracy_requirement.per_dataset 缺失或为空")
    else:
        for name, item in per.items():
            if not isinstance(item, dict) or _num(item.get("max_loss")) is None:
                errs.append(f"per_dataset.{name}.max_loss 必须是数字（单位同该数据集 score）")
            elif float(item["max_loss"]) <= 0:
                errs.append(f"per_dataset.{name}.max_loss 必须 > 0")
            elif isinstance(item, dict) and "target" in item:
                errs.append(f"per_dataset.{name}.target 已废弃（只保留 max_loss）")
    # 目标事实只有 observation 一个来源；没有第二份文件需要对账
    return errs


def _check_fp_eval(obs: dict, work: Path | None, rnd: int) -> list[str]:
    errs: list[str] = []
    base = obs.get("baseline")
    if not isinstance(base, dict) or not base:
        return ["baseline 缺失（后续判定要从 context 取 FP 基线）"]
    for name, value in base.items():
        got = value.get("score") if isinstance(value, dict) else value
        if not _num(got):
            errs.append(f"baseline.{name} 必须是数字（或 {{score: 数字}}）")
    if work and not errs:
        disk = _read_json(work / "fp_baseline.json")
        datasets = (disk or {}).get("datasets") or {}
        for name, value in base.items():
            got = value.get("score") if isinstance(value, dict) else value
            want = (datasets.get(name) or {}).get("score")
            if _num(want) and abs(float(want) - float(got)) > 1e-9:
                errs.append(f"baseline.{name}={got} 与 fp_baseline.json 的 {want} 不一致")
    return errs


def _check_strategy(obs: dict, work: Path | None, rnd: int) -> list[str]:
    errs: list[str] = []
    sha = obs.get("quant_config_sha256")
    if not isinstance(sha, str) or not SHA_RE.match(sha):
        errs.append("quant_config_sha256 缺失或不是 64 位十六进制")
    if not isinstance(obs.get("round"), int) or obs.get("round", 0) < 1:
        errs.append("round 必须是 >=1 的整数")
    if work and not errs:
        cfg = work / f"round_{rnd}" / "quant_config.yaml"
        if cfg.is_file():
            want = hashlib.sha256(cfg.read_bytes()).hexdigest()
            if want != sha:
                errs.append("quant_config_sha256 与 round_N/quant_config.yaml 的实际哈希不一致")
    return errs


def _check_evaluate(obs: dict, work: Path | None, rnd: int) -> list[str]:
    errs: list[str] = []
    ev = obs.get("eval")
    datasets = (ev or {}).get("datasets") if isinstance(ev, dict) else None
    if not isinstance(datasets, dict) or not datasets:
        return ["eval.datasets 缺失（summary 判定要从 context 取最新评测）"]
    for name, item in datasets.items():
        if not isinstance(item, dict) or not _num(item.get("score")):
            errs.append(f"eval.datasets.{name}.score 必须是数字")
            continue
        evidence = item.get("evidence")
        if not isinstance(evidence, dict) or not evidence.get("path"):
            errs.append(f"eval.datasets.{name}.evidence.path 缺失（收口读这份投影）")
    if work and not errs:
        disk = _read_json(work / f"round_{rnd}" / "eval_result.json")
        want = (disk or {}).get("datasets") or {}
        for name, item in datasets.items():
            disk_item = want.get(name) or {}
            w = disk_item.get("score")
            if _num(w) and abs(float(w) - float(item["score"])) > 1e-9:
                errs.append(f"eval.datasets.{name} 与 eval_result.json 的 {w} 不一致")
            want_ev = disk_item.get("evidence") or {}
            got_ev = item.get("evidence") or {}
            want_path = want_ev.get("path")
            if isinstance(want_path, str) and want_path and got_ev.get("path") != want_path:
                errs.append(f"eval.datasets.{name}.evidence.path 与 eval_result.json 的 {want_path} 不一致")
            want_sha = want_ev.get("sha256")
            got_sha = got_ev.get("sha256")
            if isinstance(want_sha, str) and want_sha and isinstance(got_sha, str) and got_sha and got_sha != want_sha:
                errs.append(f"eval.datasets.{name}.evidence.sha256 与 eval_result.json 不一致")
    return errs


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except Exception as exc:  # noqa: BLE001
        return _emit(False, f"invalid input: {exc}")
    gate = payload.get("gate") or {}
    obs = payload.get("observation") or {}
    state = payload.get("state") or {}
    ctx = state.get("context") or {}
    kind = gate.get("state_kind") or ""
    test_mode = not payload.get("run_id")
    work = None
    if not test_mode:
        raw = ctx.get("workdir")
        if raw:
            work = Path(raw).resolve()
    rnd = obs.get("round") or 0
    if not isinstance(rnd, int) or rnd < 1:
        rnd = 1

    if not isinstance(obs, dict) or not obs:
        return _emit(False, "observation 缺失")

    unknown = sorted(set(obs) - ALLOWED.get(kind, set()))
    if unknown:
        return _emit(False, f"{kind} 的 observation 不接受这些字段：{unknown}（会整份投影进 context，只允许约定字段）")

    if kind == "GOAL":
        errs = _check_goal(obs, work if not test_mode else None)
    elif kind == "FP_EVAL":
        errs = _check_fp_eval(obs, work if not test_mode else None, rnd)
    elif kind == "STRATEGY":
        errs = _check_strategy(obs, work if not test_mode else None, rnd)
    elif kind == "EVALUATE":
        errs = _check_evaluate(obs, work if not test_mode else None, rnd)
    else:
        return _emit(False, f"context 门禁未声明 state_kind（收到 {kind!r}）")

    if errs:
        return _emit(False, "；".join(errs))
    return _emit(True, f"{kind} 观测可进 context")


if __name__ == "__main__":
    raise SystemExit(main())
