#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""EP 门禁：只比对单卡/多卡 logits 的数值一致性，或可跳过。

ep_ok (proceed): 单卡量化 logits 与多卡 EP 量化 logits 余弦相似度 >= 0.999 且幅度偏差 <= 1e-3
ep_skip (skip): 非 MoE (config.json 无 routed experts) OR 单卡 (context.device_indices 缺省或 <=1)
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _gate_utils import is_non_moe, resolve_path, resolve_verify, resolve_workdir  # noqa: E402


def _load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _cosine_similarity(a, b):
    fa = a.flatten().astype("float64")
    fb = b.flatten().astype("float64")
    dot = float(fa @ fb)
    na = float(fa @ fa) ** 0.5
    nb = float(fb @ fb) ** 0.5
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _norm_ratio(a, b):
    fa = a.flatten().astype("float64")
    fb = b.flatten().astype("float64")
    na = float(fa @ fa) ** 0.5
    nb = float(fb @ fb) ** 0.5
    if na == 0:
        return float("inf")
    return abs(na - nb) / na


def _load_logits(path):
    import numpy as np

    return np.load(path)


def main():
    payload = json.load(sys.stdin)
    gate_cfg = payload.get("gate") or {}
    mode = gate_cfg.get("mode", "")
    obs = payload.get("observation") or {}
    expected_status = "skipped" if mode == "skip" else "ok"
    if obs.get("status") != expected_status:
        _got = obs.get("status")
        print(
            json.dumps(
                {
                    "pass": False,
                    "reason": "status mismatch: mode={}, expected={}, got={}".format(mode, expected_status, _got),
                    "verdict": {"gate_pass": False, "mode": mode, "status": _got},
                },
                ensure_ascii=False,
            )
        )
        return 0
    state_ctx = (payload.get("state") or {}).get("context") or {}
    workdir = resolve_workdir(payload)

    try:
        verify_path = resolve_verify(obs, workdir, "ep_verify_path", "ep_verify.json")
        verify = _load_json(verify_path)
    except (FileNotFoundError, json.JSONDecodeError, ValueError) as e:
        print(
            json.dumps(
                {"pass": False, "reason": "cannot read ep_verify.json: {}".format(e), "verdict": {"gate_pass": False}},
                ensure_ascii=False,
            )
        )
        return 0

    model_path = resolve_path(workdir, verify.get("model_path", ""))

    if mode == "skip":
        skip_reason = obs.get("skip_reason", "")
        if skip_reason == "single_card":
            # 默认按单卡：没给 device_indices，或只给了一张卡，都算单卡。
            # 只有明确给到两张以上才要求做 EP。
            device_indices = state_ctx.get("device_indices")
            if device_indices is None:
                device_count = 0
            elif isinstance(device_indices, list):
                device_count = len(device_indices)
            else:
                device_count = 0
            ok = device_count <= 1
            reason = "skip: single_card, device_indices={}".format(device_indices)
        elif skip_reason == "non_moe":
            config_path = os.path.join(model_path, "config.json") if model_path else ""
            non_moe = is_non_moe(_load_json(config_path)) if config_path and os.path.exists(config_path) else None
            if non_moe is None:
                print(
                    json.dumps(
                        {
                            "pass": False,
                            "reason": "cannot determine MoE status from config.json",
                            "verdict": {"gate_pass": False},
                        },
                        ensure_ascii=False,
                    )
                )
                return 0
            ok = non_moe
            reason = "skip: non_moe={}".format(non_moe)
        else:
            ok = False
            reason = "skip: unknown skip_reason={}".format(skip_reason)
        print(json.dumps({"pass": ok, "reason": reason, "verdict": {"gate_pass": ok}}, ensure_ascii=False))
        return 0

    # proceed: only compare single-card vs EP logits; structural checks are agent self-verification
    single_logits_path = resolve_path(workdir, verify.get("single_logits_path", ""))
    ep_logits_path = resolve_path(workdir, verify.get("ep_logits_path", ""))

    if not single_logits_path or not ep_logits_path:
        print(
            json.dumps(
                {"pass": False, "reason": "missing logits paths", "verdict": {"gate_pass": False}}, ensure_ascii=False
            )
        )
        return 0

    try:
        single_logits = _load_logits(single_logits_path)
        ep_logits = _load_logits(ep_logits_path)
        cos_sim = _cosine_similarity(single_logits, ep_logits)
        norm_dev = _norm_ratio(single_logits, ep_logits)
    except Exception as e:
        print(
            json.dumps(
                {"pass": False, "reason": "numerical check failed: {}".format(e), "verdict": {"gate_pass": False}},
                ensure_ascii=False,
            )
        )
        return 0

    ok = (cos_sim >= 0.999) and (norm_dev <= 1e-3)
    reason = "cosine={:.6f}(>=0.999), norm_dev={:.2e}(<=1e-3)".format(cos_sim, norm_dev)
    print(json.dumps({"pass": ok, "reason": reason, "verdict": {"gate_pass": ok}}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
