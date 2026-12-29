#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""REUSE 门禁：校验 adapt_plan.json 的决策表，并按 required 选边。

reuse_done: required == []（六个 stage 都不需要执行）
needs_base: required != []（有 stage 需要执行）

同时校验决策表本身：六个 stage 齐全、action ∈ {run,reuse,skip}、
reuse/skip 带 reason、三个数组与 stages 完全对应——写歪的计划不会带着错往下走。
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _gate_utils import resolve_path, resolve_workdir  # noqa: E402

PLAN_STAGES = ["BASE", "CALIB", "UNPACK", "SMOOTH", "ROTATE", "EP"]
ACTIONS = {"run", "reuse", "skip"}
FINGERPRINT_KEYS = ["model_fingerprint", "algorithm", "adapter_version",
                    "interface_version", "calibration_fingerprint"]


def _fail(reason, mode):
    print(json.dumps({"pass": False, "reason": reason,
                      "verdict": {"gate_pass": False, "mode": mode}},
                     ensure_ascii=False))
    return 0


def _check_plan(plan):
    """返回 (问题列表, required)。"""
    problems = []
    if not isinstance(plan, dict):
        return ["adapt_plan.json 顶层不是对象"], []
    fp = plan.get("fingerprint")
    if not isinstance(fp, dict):
        problems.append("缺少 fingerprint 对象")
    else:
        for k in FINGERPRINT_KEYS:
            if not isinstance(fp.get(k), str) or not fp.get(k):
                problems.append("fingerprint.%s 缺失或为空" % k)
    stages = plan.get("stages")
    if not isinstance(stages, dict):
        problems.append("缺少 stages 对象")
        stages = {}
    missing = [s for s in PLAN_STAGES if s not in stages]
    extra = [s for s in stages if s not in PLAN_STAGES]
    if missing:
        problems.append("stages 缺 %s" % ",".join(missing))
    if extra:
        problems.append("stages 多出 %s" % ",".join(extra))
    by_action = {"run": [], "reuse": [], "skip": []}
    for s in PLAN_STAGES:
        item = stages.get(s)
        if not isinstance(item, dict):
            problems.append("stages.%s 不是对象" % s)
            continue
        action = item.get("action")
        if action not in ACTIONS:
            problems.append("stages.%s.action=%r 非法" % (s, action))
            continue
        if action in ("reuse", "skip") and not item.get("reason"):
            problems.append("stages.%s 为 %s 但缺 reason" % (s, action))
        by_action[action].append(s)
    for key in ("required", "reused", "skipped"):
        if key not in plan:
            problems.append("缺少 %s 数组" % key)
    if not problems:
        for key, action in (("required", "run"), ("reused", "reuse"), ("skipped", "skip")):
            if sorted(plan.get(key) or []) != sorted(by_action[action]):
                problems.append("%s=%s 与 stages 不一致（应为 %s）"
                                % (key, plan.get(key), by_action[action]))
    return problems, list(plan.get("required") or [])


def main():
    payload = json.load(sys.stdin)
    gate_cfg = payload.get("gate") or {}
    mode = gate_cfg.get("mode", "")
    obs = payload.get("observation") or {}
    expected_status = "skipped" if mode == "skip" else "ok"
    if obs.get("status") != expected_status:
        return _fail("status mismatch: mode=%s, expected=%s, got=%s"
                     % (mode, expected_status, obs.get("status")), mode)

    workdir = resolve_workdir(payload)
    plan_path = resolve_path(workdir, obs.get("adapt_plan_path") or "adapt_plan.json")
    try:
        with open(plan_path, "r", encoding="utf-8") as f:
            plan = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        return _fail("cannot read adapt_plan.json: %s" % exc, mode)

    problems, required = _check_plan(plan)
    if problems:
        return _fail("adapt_plan.json 不合法：%s" % "；".join(problems), mode)

    if mode == "reuse_all":
        ok = len(required) == 0
    elif mode == "needs_base":
        ok = len(required) > 0
    else:
        return _fail("未知 mode=%r" % mode, mode)

    print(json.dumps({"pass": ok,
                      "reason": "required=%s (count=%d), mode=%s"
                                % (required, len(required), mode),
                      "verdict": {"gate_pass": ok}}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
