#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SMOOTH 门禁：验证 smooth 接口已实现 + 最终 logits 一致，或可跳过。

smooth_ok (proceed):
  adapter isinstance 5 个 smooth 接口之一 AND 两趟采集的最终 logits 对上：
  只比采集尾部产出的 `*.safetensors` 末位分布，`cosine >= 0.99`。

smooth_skip (skip):
  - practice.yaml spec.process 里没有 smooth 家族算法（不需要 smooth）；
  - 或 agent 主动跳过：`skip_reason == "cosine_below_threshold"` 且实测 `cosine < 0.99`。
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _gate_utils import probe_caps, resolve_path, resolve_verify, resolve_workdir  # noqa: E402

SMOOTH_FAMILY = {"smooth_quant", "flex_smooth_quant", "flex_awq_ssz", "iter_smooth", "oasq", "kv_smooth"}
MIN_COSINE = 0.99


def _load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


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


def _cosine(a, b):
    import numpy as np

    fa = np.asarray(a, dtype="float64").reshape(-1)
    fb = np.asarray(b, dtype="float64").reshape(-1)
    na = float(fa @ fa) ** 0.5
    nb = float(fb @ fb) ** 0.5
    if na == 0 or nb == 0:
        return 0.0
    return float(fa @ fb) / (na * nb)


def _evaluate(before, after):
    """返回 (passed, reason, metrics)。"""
    import numpy as np

    left = _single_vector(before)
    right = _single_vector(after)
    if left.shape != right.shape:
        return False, "vocabulary mismatch: {} vs {}".format(left.shape, right.shape), {}
    if not (np.isfinite(left).all() and np.isfinite(right).all()):
        return False, "logits contain NaN or Inf", {}

    difference = right - left
    mse = float(np.mean(difference**2))
    power = float(np.mean(left**2))
    relative_mse = mse / power if power else float("inf")
    cos_sim = _cosine(left, right)
    passed = cos_sim >= MIN_COSINE
    reason = "last-position: cosine={:.6f} (>= {}), relative_mse={:.3e} (diagnostic)".format(
        cos_sim, MIN_COSINE, relative_mse
    )
    metrics = {
        "relative_mse": relative_mse,
        "cosine_similarity": cos_sim,
        "mse": mse,
        "max_abs_error": float(np.max(np.abs(difference))),
    }
    return passed, reason, metrics


def _has_smooth_family(practice_path):
    """检查 practice.yaml 的 spec.process 列表中是否有 smooth 家族算法。"""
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
            if ptype in SMOOTH_FAMILY:
                return True
        return False
    except Exception:
        return None


def _fail(reason, **verdict):
    verdict.setdefault("gate_pass", False)
    print(json.dumps({"pass": False, "reason": reason, "verdict": verdict}, ensure_ascii=False))
    return 0


def _pass(reason, **verdict):
    verdict.setdefault("gate_pass", True)
    print(json.dumps({"pass": True, "reason": reason, "verdict": verdict}, ensure_ascii=False))
    return 0


def main():
    payload = json.load(sys.stdin)
    gate_cfg = payload.get("gate") or {}
    mode = gate_cfg.get("mode", "")
    obs = payload.get("observation") or {}
    expected_status = "skipped" if mode == "skip" else "ok"
    if obs.get("status") != expected_status:
        return _fail(
            "status mismatch: mode={}, expected={}, got={}".format(mode, expected_status, obs.get("status")),
            mode=mode,
            status=obs.get("status"),
        )
    state_ctx = (payload.get("state") or {}).get("context") or {}
    workdir = resolve_workdir(payload)

    try:
        verify_path = resolve_verify(obs, workdir, "smooth_verify_path", "smooth_verify.json")
        verify = _load_json(verify_path)
    except (FileNotFoundError, json.JSONDecodeError, ValueError) as e:
        return _fail("cannot read smooth_verify.json: {}".format(e))

    model_type = verify.get("model_type", "")
    model_path = resolve_path(workdir, verify.get("model_path", ""))

    if mode == "skip":
        practice_path = resolve_path(workdir, verify.get("practice_path") or state_ctx.get("practice_path", ""))
        has_smooth = _has_smooth_family(practice_path)

        # 路径 1：practice 里没有 smooth 家族 → 合法跳过
        if has_smooth is False:
            return _pass("skip: has_smooth_family=False (no smooth in practice.yaml)")

        # 路径 2：practice 有 smooth，但 agent 判定对该模型有害
        skip_reason = verify.get("skip_reason", "")
        cosine_val = verify.get("cosine_similarity", None)
        if skip_reason != "cosine_below_threshold":
            if has_smooth is None:
                return _fail("cannot determine smooth family from practice.yaml and no skip_reason provided")
            return _fail("skip requested but practice.yaml has smooth family and no valid skip_reason")
        if cosine_val is None:
            return _fail("skip_reason=cosine_below_threshold but cosine_similarity missing")
        if cosine_val >= MIN_COSINE:
            return _fail("skip_reason=cosine_below_threshold but cosine={:.6f} >= {}".format(cosine_val, MIN_COSINE))
        try:
            caps = probe_caps(payload, model_type, model_path)
        except Exception as e:
            return _fail("isinstance check failed: {}".format(e))
        if not bool(caps.get("smooth")):
            return _fail("skip_reason=cosine_below_threshold but adapter does not implement smooth interface")
        return _pass(
            "skip: smooth attempted but cosine={:.6f} < {}, skip_reason=cosine_below_threshold".format(
                cosine_val, MIN_COSINE
            )
        )

    try:
        caps = probe_caps(payload, model_type, model_path)
    except Exception as e:
        return _fail("isinstance check failed: {}".format(e))
    if not bool(caps.get("smooth")):
        return _fail("adapter does not implement any smooth interface")

    before_path = resolve_path(workdir, verify.get("before_logits_path", ""))
    after_path = resolve_path(workdir, verify.get("after_logits_path", ""))
    if not before_path or not after_path:
        return _fail("missing logits paths")

    try:
        before = _load_array(before_path)
        after = _load_array(after_path)
    except Exception as e:
        return _fail("cannot load logits: {}".format(e))

    try:
        passed, reason, metrics = _evaluate(before, after)
    except Exception as e:
        return _fail("logits comparison failed: {}".format(e))

    if not passed:
        return _fail(reason, **metrics)
    return _pass("isinstance=True, " + reason, **metrics)


if __name__ == "__main__":
    sys.exit(main())
