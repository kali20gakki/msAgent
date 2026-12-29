#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ROTATE 门禁：验证 rotate 接口已实现 + logits 余弦相似度，或可跳过。

rotate_ok (proceed): adapter isinstance 4 rotate 接口之一 AND 两趟采集的最终 logits 对上：
  只比采集尾部产出的 `*.safetensors` 末位分布，`cosine >= 0.999`（`relative_mse` 仅作诊断），
  comparison JSON 在场时核对其 `cosine_similarity`，不依赖 `passed`。
rotate_skip (skip): practice.yaml 无 rotate 家族算法 OR (cosine_below_threshold AND isinstance rotate interface AND cosine < 0.999)
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _gate_utils import probe_caps, resolve_path, resolve_verify, resolve_workdir  # noqa: E402

ROTATE_FAMILY = {"quarot", "adapt_rotation", "online_quarot"}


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


MAX_RELATIVE_MSE = 1e-2
MIN_COSINE = 0.999


def _load_array(path):
    """读采集尾部写出的 safetensors；其它格式不再支持。"""
    import numpy as np

    if not str(path).endswith(".safetensors"):
        raise ValueError("logits must be a .safetensors from the capture tail: {}".format(path))
    from safetensors.numpy import load_file

    payload = load_file(str(path))
    if not payload:
        raise ValueError("empty safetensors file")
    key = "logits" if "logits" in payload else sorted(payload)[0]
    return np.asarray(payload[key], dtype="float64")


_load_logits = _load_array


def _single_vector(array):
    """校验只剩一个位置（采集尾部应已取 [:, -1, :]），返回该位置的分布。"""
    import numpy as np

    flat = np.asarray(array, dtype="float64")
    if flat.ndim == 0:
        raise ValueError("logits must keep a vocabulary dimension")
    positions = int(np.prod(flat.shape[:-1])) if flat.ndim > 1 else 1
    if positions != 1:
        raise ValueError(
            f"logits must hold exactly one position, got shape {tuple(flat.shape)}; "
            "slice [:, -1, :] in the capture tail"
        )
    return flat.reshape(-1, flat.shape[-1])[0]


def _compare(before, after):
    """比末位 relative_mse + cosine。"""
    import numpy as np

    a = _single_vector(before)
    b = _single_vector(after)
    if a.shape != b.shape:
        return False, "shape mismatch: {} vs {}".format(a.shape, b.shape), {}
    diff = b - a
    denom = float(np.mean(np.square(a)))
    mse = float(np.mean(np.square(diff)))
    rel = mse / denom if denom > 0 else float("inf")
    cos = _cosine_similarity(a, b)
    ok = cos >= MIN_COSINE  # relative_mse 只进 detail，不参与判定
    detail = "last-position: cosine={:.6f} (>= {}), relative_mse={:.3e} (diagnostic)".format(cos, MIN_COSINE, rel)
    return (
        ok,
        detail,
        {
            "relative_mse": rel,
            "cosine_similarity": cos,
            "mse": mse,
            "max_abs_error": float(np.max(np.abs(diff))),
        },
    )


def _has_rotate_family(practice_path):
    if not practice_path or not os.path.exists(practice_path):
        return None
    try:
        import yaml

        with open(practice_path, "r", encoding="utf-8") as f:
            practice = yaml.safe_load(f)
        task = practice.get("task", practice)
        spec = task.get("spec", {})
        process = spec.get("process", [])
        for p in process:
            ptype = p.get("type", "")
            if ptype in ROTATE_FAMILY:
                return True
        return False
    except Exception:
        return None


def _check_isinstance_rotate(payload, model_type, model_path):
    try:
        caps = probe_caps(payload, model_type, model_path)
    except Exception as e:
        return False, "probe failed: {}".format(e)
    return bool(caps.get("rotate")), "isinstance(rotate interface)={} (adapter={})".format(
        bool(caps.get("rotate")), caps.get("adapter_class", "?")
    )


def main():
    payload = json.load(sys.stdin)
    gate_cfg = payload.get("gate") or {}
    mode = gate_cfg.get("mode", "")
    obs = payload.get("observation") or {}
    expected_status = "skipped" if mode == "skip" else "ok"
    if (payload.get("observation") or {}).get("status") != expected_status:
        _got = (payload.get("observation") or {}).get("status")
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
        verify_path = resolve_verify(obs, workdir, "rotate_verify_path", "rotate_verify.json")
        verify = _load_json(verify_path)
    except (FileNotFoundError, json.JSONDecodeError, ValueError) as e:
        print(
            json.dumps(
                {
                    "pass": False,
                    "reason": "cannot read rotate_verify.json: {}".format(e),
                    "verdict": {"gate_pass": False},
                },
                ensure_ascii=False,
            )
        )
        return 0

    model_type = verify.get("model_type", "")
    model_path = resolve_path(workdir, verify.get("model_path", ""))

    if mode == "skip":
        skip_reason = obs.get("skip_reason", "")
        practice_path = resolve_path(workdir, verify.get("practice_path") or state_ctx.get("practice_path", ""))
        has_rotate = _has_rotate_family(practice_path)

        # Path 1: no rotate family in practice.yaml → legitimate skip
        if has_rotate is False:
            print(
                json.dumps(
                    {"pass": True, "reason": "skip: has_rotate_family=False", "verdict": {"gate_pass": True}},
                    ensure_ascii=False,
                )
            )
            return 0

        # Path 2: cosine_below_threshold — rotate was attempted but cosine < 0.999
        if skip_reason == "cosine_below_threshold":
            reported_cos = verify.get("cosine_similarity", 1.0)
            if not isinstance(reported_cos, (int, float)):
                print(
                    json.dumps(
                        {
                            "pass": False,
                            "reason": "cosine_below_threshold skip but cosine_similarity not numeric",
                            "verdict": {"gate_pass": False},
                        },
                        ensure_ascii=False,
                    )
                )
                return 0
            if reported_cos >= MIN_COSINE:
                print(
                    json.dumps(
                        {
                            "pass": False,
                            "reason": "cosine_below_threshold skip but cosine={:.6f} >= {}, should proceed".format(
                                reported_cos, MIN_COSINE
                            ),
                            "verdict": {"gate_pass": False},
                        },
                        ensure_ascii=False,
                    )
                )
                return 0
            # Verify isinstance rotate interface
            is_rotate, _detail = _check_isinstance_rotate(payload, model_type, model_path)
            if not is_rotate:
                print(
                    json.dumps(
                        {
                            "pass": False,
                            "reason": "cosine_below_threshold skip but adapter does not implement rotate interface",
                            "verdict": {"gate_pass": False},
                        },
                        ensure_ascii=False,
                    )
                )
                return 0
            # Verify logits exist and recompute cosine
            before_path = resolve_path(workdir, verify.get("before_logits_path", ""))
            after_path = resolve_path(workdir, verify.get("after_logits_path", ""))
            if before_path and after_path and os.path.exists(before_path) and os.path.exists(after_path):
                try:
                    ok_recheck, detail_recheck, _metrics = _compare(_load_array(before_path), _load_array(after_path))
                    if ok_recheck:
                        print(
                            json.dumps(
                                {
                                    "pass": False,
                                    "reason": "gate recomputed {} should proceed".format(detail_recheck),
                                    "verdict": {"gate_pass": False},
                                },
                                ensure_ascii=False,
                            )
                        )
                        return 0
                    reason = "skip: rotate attempted, " + detail_recheck
                except Exception as e:
                    reason = (
                        "skip: rotate attempted, reported cosine={:.6f} < {} (gate recomputation failed: {})".format(
                            reported_cos, MIN_COSINE, e
                        )
                    )
            else:
                reason = "skip: rotate attempted but cosine={:.6f} < {} (isinstance=True, logits not available for recheck)".format(
                    reported_cos, MIN_COSINE
                )
            print(json.dumps({"pass": True, "reason": reason, "verdict": {"gate_pass": True}}, ensure_ascii=False))
            return 0

        # Unknown skip reason with rotate family present
        if has_rotate is True:
            print(
                json.dumps(
                    {
                        "pass": False,
                        "reason": "skip: has_rotate_family=True but no valid skip_reason (got '{}')".format(
                            skip_reason
                        ),
                        "verdict": {"gate_pass": False},
                    },
                    ensure_ascii=False,
                )
            )
            return 0

        print(
            json.dumps(
                {
                    "pass": False,
                    "reason": "cannot determine rotate family from practice.yaml",
                    "verdict": {"gate_pass": False},
                },
                ensure_ascii=False,
            )
        )
        return 0

    # proceed: isinstance + cosine
    is_ok, _detail = _check_isinstance_rotate(payload, model_type, model_path)

    if not is_ok:
        print(
            json.dumps(
                {
                    "pass": False,
                    "reason": "adapter does not implement any rotate interface",
                    "verdict": {"gate_pass": False},
                },
                ensure_ascii=False,
            )
        )
        return 0

    float_logits_path = resolve_path(workdir, verify.get("before_logits_path", ""))
    rotate_logits_path = resolve_path(workdir, verify.get("after_logits_path", ""))

    if not float_logits_path or not rotate_logits_path:
        print(
            json.dumps(
                {"pass": False, "reason": "missing logits paths", "verdict": {"gate_pass": False}}, ensure_ascii=False
            )
        )
        return 0

    try:
        float_logits = _load_array(float_logits_path)
        rotate_logits = _load_array(rotate_logits_path)
        ok, detail, verdict = _compare(float_logits, rotate_logits)
    except Exception as e:
        print(
            json.dumps(
                {"pass": False, "reason": "logits comparison failed: {}".format(e), "verdict": {"gate_pass": False}},
                ensure_ascii=False,
            )
        )
        return 0

    # comparison JSON 必须在场且结论一致，避免"自己说通过"
    comparison = verify.get("comparison_path")
    if not comparison:
        verdict["gate_pass"] = False
        print(
            json.dumps(
                {
                    "pass": False,
                    "reason": "missing comparison_path; run references/common/scripts/compare_logits.py",
                    "verdict": verdict,
                },
                ensure_ascii=False,
            )
        )
        return 0
    if comparison:
        comparison_path = resolve_path(workdir, comparison)
        try:
            recorded = _load_json(comparison_path)
        except Exception as e:
            verdict["gate_pass"] = False
            print(
                json.dumps(
                    {"pass": False, "reason": "cannot read comparison json: {}".format(e), "verdict": verdict},
                    ensure_ascii=False,
                )
            )
            return 0
        recorded_cos = (recorded.get("metrics") or {}).get("cosine_similarity")
        if isinstance(recorded_cos, (float, int)) and recorded_cos < MIN_COSINE:
            verdict["gate_pass"] = False
            print(
                json.dumps(
                    {
                        "pass": False,
                        "reason": "comparison json cosine={:.6f} < {}".format(recorded_cos, MIN_COSINE),
                        "verdict": verdict,
                    },
                    ensure_ascii=False,
                )
            )
            return 0

    verdict["gate_pass"] = ok
    print(json.dumps({"pass": ok, "reason": "isinstance=True, " + detail, "verdict": verdict}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
