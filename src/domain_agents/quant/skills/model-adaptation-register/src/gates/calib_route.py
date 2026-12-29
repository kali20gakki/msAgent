#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CALIB gate: verify fallback quant success + required .weight keys present, or skip."""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _gate_utils import probe_caps, resolve_path, resolve_verify, resolve_workdir  # noqa: E402


def _load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _get_safetensors_keys(path):
    try:
        from safetensors import safe_open

        keys = set()
        # framework="numpy"：门禁只读键名，不能让 safetensors 去加载 torch/torch_npu。
        # 用 pt 时在没装 NPU 运行时（或缺 LD_LIBRARY_PATH）的机器上会直接失败：
        # "Failed to load the backend extension: torch_npu"。
        with safe_open(path, framework="numpy") as f:
            for k in f.keys():
                keys.add(k)
        return keys
    except ImportError:
        return None


def _get_model_weight_keys(model_path):
    all_keys = set()
    for name in os.listdir(model_path):
        if name.endswith(".safetensors"):
            keys = _get_safetensors_keys(os.path.join(model_path, name))
            if keys is not None:
                all_keys.update(keys)
    return all_keys


def _get_export_keys(export_path):
    all_keys = set()
    for name in os.listdir(export_path):
        if name.endswith(".safetensors"):
            keys = _get_safetensors_keys(os.path.join(export_path, name))
            if keys is not None:
                all_keys.update(keys)
    return all_keys


def _check_reuse_verified(workdir, state_ctx):
    adapt_plan_path = os.path.join(workdir, "adapt_plan.json")
    try:
        plan = _load_json(adapt_plan_path)
    except (FileNotFoundError, json.JSONDecodeError):
        return False, "adapt_plan.json not found or invalid"
    reused = plan.get("reused", [])
    if "CALIB" in reused:
        return True, "CALIB in adapt_plan.json.reused"
    return False, "CALIB not in adapt_plan.json.reused (reused={})".format(reused)


def _check_pipeline_interface(payload, state_ctx):
    model_type = state_ctx.get("model_type", "")
    model_path = state_ctx.get("model_path", "")
    try:
        caps = probe_caps(payload, model_type, model_path)
    except Exception as e:
        return False, "probe failed: {}".format(e)
    ok = bool(caps.get("pipeline_interface"))
    return ok, "isinstance(PipelineInterface)={} (adapter={})".format(ok, caps.get("adapter_class", "?"))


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
        verify_path = resolve_verify(obs, workdir, "calib_verify_path", "calib_verify.json")
        verify = _load_json(verify_path)
    except (FileNotFoundError, json.JSONDecodeError, ValueError) as e:
        print(
            json.dumps(
                {
                    "pass": False,
                    "reason": "cannot read calib_verify.json: {}".format(e),
                    "verdict": {"gate_pass": False},
                },
                ensure_ascii=False,
            )
        )
        return 0
    apiversion = verify.get("apiversion", "")
    if mode == "skip":
        if apiversion == "modelslim_convert":
            print(
                json.dumps(
                    {"pass": True, "reason": "skip: apiversion=modelslim_convert", "verdict": {"gate_pass": True}},
                    ensure_ascii=False,
                )
            )
            return 0
        has_iface, iface_reason = _check_pipeline_interface(payload, state_ctx)
        reuse_ok, reuse_reason = _check_reuse_verified(workdir, state_ctx)
        if has_iface and reuse_ok:
            print(
                json.dumps(
                    {
                        "pass": True,
                        "reason": "skip: {} AND {}".format(iface_reason, reuse_reason),
                        "verdict": {"gate_pass": True},
                    },
                    ensure_ascii=False,
                )
            )
        else:
            print(
                json.dumps(
                    {
                        "pass": False,
                        "reason": "skip requires both isinstance(PipelineInterface) AND CALIB in reused; got: iface={} ({}), reuse={} ({})".format(
                            has_iface, iface_reason, reuse_ok, reuse_reason
                        ),
                        "verdict": {"gate_pass": False},
                    },
                    ensure_ascii=False,
                )
            )
        return 0
    exit_code = verify.get("fallback_quant_exit_code", -1)
    model_path = resolve_path(workdir, verify.get("model_path", ""))
    export_path = resolve_path(workdir, verify.get("export_path", ""))
    if exit_code != 0:
        print(
            json.dumps(
                {
                    "pass": False,
                    "reason": "fallback_quant_exit_code={} (expected 0)".format(exit_code),
                    "verdict": {"gate_pass": False},
                },
                ensure_ascii=False,
            )
        )
        return 0
    if not model_path or not export_path:
        print(
            json.dumps(
                {
                    "pass": False,
                    "reason": "missing model_path or export_path in calib_verify.json",
                    "verdict": {"gate_pass": False},
                },
                ensure_ascii=False,
            )
        )
        return 0
    try:
        orig_keys = _get_model_weight_keys(model_path)
        export_keys = _get_export_keys(export_path)
    except Exception as e:
        print(
            json.dumps(
                {"pass": False, "reason": "failed to read weight keys: {}".format(e), "verdict": {"gate_pass": False}},
                ensure_ascii=False,
            )
        )
        return 0
    if orig_keys is None or export_keys is None:
        print(
            json.dumps(
                {"pass": False, "reason": "safetensors library not available", "verdict": {"gate_pass": False}},
                ensure_ascii=False,
            )
        )
        return 0
    orig_weight_keys = {k for k in orig_keys if k.endswith(".weight")}
    export_weight_keys = {k for k in export_keys if k.endswith(".weight")}
    mtp_weight_exempt = {k for k in orig_weight_keys if k.startswith("mtp.")}
    required_weight_keys = orig_weight_keys - mtp_weight_exempt
    missing_weight_keys = required_weight_keys - export_weight_keys
    extra_weight_keys = export_weight_keys - orig_weight_keys
    ok = len(missing_weight_keys) == 0
    reason = (
        "exit_code=0, .weight key presence only (no value check; "
        "non-.weight keys and extra export keys ignored): "
        "orig_weight_keys={}, export_weight_keys={}, required_weight_keys={}, "
        "missing={}, extra_ignored={}, mtp_weight_exempt={}, sample_missing={}"
    ).format(
        len(orig_weight_keys),
        len(export_weight_keys),
        len(required_weight_keys),
        len(missing_weight_keys),
        len(extra_weight_keys),
        len(mtp_weight_exempt),
        sorted(missing_weight_keys)[:3],
    )

    print(json.dumps({"pass": ok, "reason": reason, "verdict": {"gate_pass": ok}}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
