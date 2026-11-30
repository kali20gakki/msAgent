#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""门禁共用的业务文件读取。

引擎只给 context 与 observation；业务参数（goal、round、eval 需求）
由业务自己写在 workdir 里的文件承载，门禁从文件读，不从引擎要参数。
"""
from __future__ import annotations

import json
from pathlib import Path


def workdir(payload: dict) -> Path | None:
    state = payload.get("state") or {}
    ctx = state.get("context") or {}
    raw = ctx.get("workdir") or payload.get("workdir")
    return Path(raw).resolve() if raw else None


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def goal(payload: dict) -> dict:
    """目标事实：`context.states.GOAL` 的顶层字段是唯一来源；GOAL 状态自己跑门禁时
    context 里还没有投影，就用本次 observation（同一份事实，尚未入 context）。"""
    ctx = context(payload)
    keys = ("model_path", "model_type", "save_path", "device_type", "device_indices",
            "accuracy_requirement", "fp_baseline")
    for holder in ((ctx.get("states") or {}).get("GOAL"), ctx.get("goal"), payload.get("observation")):
        if isinstance(holder, dict):
            got = {k: holder[k] for k in keys if k in holder}
            if got:
                return got
    return {}


def current_round(payload: dict, obs: dict) -> int:
    """本轮轮次：观测优先，其次 goal，再次 1。"""
    raw = obs.get("round")
    if raw in (None, ""):
        raw = goal(payload).get("round")
    try:
        return int(raw) if raw not in (None, "") else 1
    except (TypeError, ValueError):
        return 1


def config_digest(payload: dict) -> str | None:
    """本轮量化配置摘要：优先 `context.states.STRATEGY.quant_config_sha256`，回落到 strategy.json。"""
    ctx = context(payload)
    got = ((ctx.get("states") or {}).get("STRATEGY") or {}).get("quant_config_sha256")
    if got:
        return got
    wd = workdir(payload)
    if not wd:
        return None
    rnd = current_round(payload, {})
    strat = _read_json(wd / f"round_{rnd}" / "strategy.json")
    return ((strat.get("quant_config") or {}).get("sha256"))

def latest_round_dir(wd: Path) -> tuple[Path | None, int]:
    rounds = []
    for p in wd.glob("round_*"):
        tail = p.name.split("_")[1]
        if p.is_dir() and tail.isdigit():
            rounds.append((int(tail), p))
    if not rounds:
        return None, 0
    n, path = max(rounds)
    return path, n


def eval_data(payload: dict) -> tuple[dict | None, int | None]:
    """最新一次评测事实：优先 `context.states.EVALUATE.eval`，回落到最新一轮的 eval_result.json。

    评测结果属于“每轮都会变”的交付物，所以 context 里存的是**最新一次**的副本
    （引擎每次离开 EVALUATE 都会覆盖投影）；需要逐轮历史时再看 history / 审计链。
    """
    ctx = context(payload)
    ev = ((ctx.get("states") or {}).get("EVALUATE") or {})
    for key in ("eval", "eval_result", "datasets_only"):
        got = ev.get(key)
        if isinstance(got, dict) and got.get("datasets"):
            return got, ev.get("round")
    wd = workdir(payload)
    if not wd:
        return None, None
    path, n = latest_round_dir(wd)
    if path is None:
        return None, None
    f = path / "eval_result.json"
    if not f.is_file():
        return None, n
    try:
        return json.loads(f.read_text(encoding="utf-8-sig")), n
    except Exception:  # noqa: BLE001
        return None, n


def _num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def accuracy_requirement(goal_data: dict) -> dict | None:
    """goal.accuracy_requirement：只支持按数据集的**允许损失**（绝对百分点）。

    形如 {"per_dataset":{"gsm8k":{"max_loss":1.0}}}；数值单位与该数据集分数一致。
    """
    req = goal_data.get("accuracy_requirement")
    if not isinstance(req, dict):
        return None
    per = req.get("per_dataset")
    if not isinstance(per, dict) or not per:
        return None
    return req


def dataset_names(goal_data: dict) -> list[str]:
    return list(((accuracy_requirement(goal_data) or {}).get("per_dataset") or {}).keys())


def effective_requirement(goal_data: dict, name: str) -> dict | None:
    """取某数据集的配置：per_dataset[name]，没有全局默认。"""
    req = accuracy_requirement(goal_data)
    if not req:
        return None
    ov = (req.get("per_dataset") or {}).get(name)
    return dict(ov) if isinstance(ov, dict) else None


def eval_structure_errors(goal_data: dict, eval_data: dict) -> list[str]:
    """只查评测结果本身：覆盖 goal 的数据集、score/config_digest/evidence 齐全。

    不做业务判定，不读 goal 的 max_loss，也不信 is_satisfied。
    """
    errors: list[str] = []
    datasets = eval_data.get("datasets") or {}
    if not isinstance(datasets, dict) or not datasets:
        return ["eval_result.datasets 为空"]
    names = dataset_names(goal_data)
    if not names:
        return ["goal.accuracy_requirement.per_dataset 为空"]
    for name in names:
        item = datasets.get(name)
        if not isinstance(item, dict):
            errors.append(f"缺少数据集评测: {name}")
            continue
        if _num(item.get("score")) is None:
            errors.append(f"{name} score 非数值")
        if not item.get("config_digest"):
            errors.append(f"{name} config_digest 缺失")
        if not (item.get("evidence") or {}).get("path"):
            errors.append(f"{name} evidence 缺失")
    return errors


def context(payload: dict) -> dict:
    """run 级事实都在这里：workdir、以及各状态离开时投影进来的 observation。"""
    state = payload.get("state") or {}
    return state.get("context") or {}


def baseline_score(goal_data: dict, name: str, fp_data: dict | None = None,
                   ctx: dict | None = None):
    """FP baseline 取值顺序：goal.fp_baseline → context → work/fp_baseline.json（run 级，不随轮次）。

    基线是"整个 run 量一次、全程复用"的 run 级事实，所以首选 context：
    FP_EVAL 的 observation 带 `baseline: {<dataset>: score}`，引擎离开该状态时把它
    投影进 `context.states.FP_EVAL`，之后所有门禁都能直接读，不用猜轮次目录。
    `fp_data` 只作旧数据的兜底。
    """
    fp = ((goal_data.get("fp_baseline") or {}).get("datasets") or {}).get(name) or {}
    base = _num(fp.get("score"))
    if base is None and ctx:
        states = ctx.get("states") or {}
        for holder in ((ctx.get("fp_baseline") or {}),
                       (states.get("FP_EVAL") or {}).get("baseline") or {},
                       (states.get("FP_EVAL") or {}).get("fp_baseline") or {}):
            got = holder.get(name) if isinstance(holder, dict) else None
            if isinstance(got, dict):
                got = got.get("score")
            base = _num(got)
            if base is not None:
                break
    if base is None and fp_data:
        item = (fp_data.get("datasets") or {}).get(name) or {}
        base = _num(item.get("score"))
    return base


def eval_errors(goal_data: dict, eval_data: dict, *, require_satisfied: bool,
                fp_data: dict | None = None, ctx: dict | None = None) -> list[str]:
    """业务判定：按 goal 的 per_dataset 重算，不读 eval_result 的 target/is_satisfied。

    require_satisfied=False 时只做结构校验；True 时追加逐数据集达标判定。
    """
    errors = eval_structure_errors(goal_data, eval_data)
    if not require_satisfied or errors:
        return errors
    datasets = eval_data.get("datasets") or {}
    for name in dataset_names(goal_data):
        item = datasets.get(name) or {}
        effective = effective_requirement(goal_data, name) or {}
        score = _num(item.get("score"))
        max_loss = _num(effective.get("max_loss"))
        if max_loss is None:
            errors.append(f"{name} 缺 per_dataset.max_loss")
            continue
        base = baseline_score(goal_data, name, fp_data, ctx)
        if base is None:
            errors.append(f"{name} 缺 FP baseline（goal.fp_baseline / context.states.FP_EVAL.baseline / "
                          f"fp_baseline.json 都没有）")
            continue
        loss = base - score
        if loss > max_loss:
            errors.append(f"{name} 未达标：loss={loss:.4f} > max_loss={max_loss}")
    return errors
