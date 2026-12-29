#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""BASE 门禁：验证 PluginModelFactory 能创建**专属** adapter。

base_ok: model_type 命中注册表，且 factory 给出的实例来自专属 adapter 模块，
不是 `default` 兜底。

注意：PluginModelFactory 在 model_type 未注册时会回退到 `default` 入口
（`msmodelslim.model.default`）。仅判断 `adapter is not None` 会把这个兜底
实例当成适配成功，因此这里额外校验注册表命中情况与 adapter 来源模块。
"""

import json
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _gate_utils import probe_caps  # noqa: E402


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
    model_type = obs.get("model_type") or state_ctx.get("model_type", "")
    model_path = obs.get("model_path") or state_ctx.get("model_path", "")

    if not model_type or not model_path:
        print(
            json.dumps(
                {"pass": False, "reason": "missing model_type or model_path", "verdict": {"gate_pass": False}},
                ensure_ascii=False,
            )
        )
        return 0

    registered = False
    try:
        caps = probe_caps(payload, model_type, model_path)
        registered = bool(caps.get("registered"))
        adapter_class = caps.get("adapter_class") or "?"
        adapter_module = caps.get("adapter_module") or ""
        fallback = bool(caps.get("default_fallback")) or adapter_module.startswith("msmodelslim.model.default")
        if not registered:
            ok = False
            reason = (
                "model_type '{}' is not registered; factory fell back to the 'default' "
                "adapter ({}). Register the adapter in config/config.ini and rerun install.sh.".format(
                    model_type, adapter_class
                )
            )
        elif fallback:
            ok = False
            reason = (
                "model_type '{}' resolved to fallback adapter {} from msmodelslim.model.default; "
                "a dedicated adapter is required".format(model_type, adapter_class)
            )
        else:
            ok = True
            reason = "dedicated adapter registered, adapter type={} module={}".format(adapter_class, adapter_module)
    except Exception as e:
        ok = False
        reason = "probe failed: {}".format(e)
        traceback.print_exc(file=sys.stderr)

    print(
        json.dumps(
            {
                "pass": ok,
                "reason": reason,
                "verdict": {"gate_pass": ok, "registered": registered, "model_type": model_type},
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
