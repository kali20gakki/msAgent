#!/usr/bin/env python3
"""ADAPT 成功门禁：真加载 adapter，并校验声明协议确实继承 interface_hub。"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from biz import goal as _goal  # noqa: E402


def emit(passed: bool, reason: str) -> int:
    print(json.dumps({"pass": passed, "reason": reason,
                      "verdict": {"gate_pass": passed}}, ensure_ascii=False))
    return 0


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    payload = json.load(sys.stdin)
    obs = payload.get("observation") or {}
    if not payload.get("run_id"):
        return emit(obs.get("status") == "ok" and not obs.get("state_failure"),
                    f"status={obs.get('status')!r}")
    if obs.get("status") != "ok" or obs.get("state_failure"):
        return emit(False, f"observation not ok: {obs.get('status')!r}")

    state = payload.get("state") or {}
    goal = _goal(payload)
    ctx = state.get("context") or {}
    raw_work = ctx.get("workdir")
    if not raw_work:
        return emit(False, "workdir missing")
    workdir = Path(raw_work).resolve()
    round_no = str(obs.get("round") or goal.get("round") or "1")
    raw_result = obs.get("adapt_result_path")
    if raw_result:
        result_path = Path(raw_result)
        if not result_path.is_absolute():
            result_path = workdir / result_path
    else:
        result_path = workdir / f"round_{round_no}/adapt_result.json"
    if not result_path.is_file():
        return emit(False, f"adapt_result missing: {result_path}")
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return emit(False, f"adapt_result invalid: {exc}")
    if result.get("status") != "ok":
        return emit(False, "adapt status not ok")
    model_path = goal.get("model_path")
    if not model_path or not Path(model_path).exists():
        return emit(False, "goal model_path missing")
    ev = result.get("evidence") or {}
    ep = ev.get("path")
    if not ep:
        return emit(False, "adapt evidence missing")
    p = Path(ep)
    if not p.is_absolute():
        p = workdir / p
    if not p.is_file() or p.stat().st_size <= 0:
        return emit(False, "adapt evidence empty")
    if ev.get("sha256") and sha(p) != ev["sha256"]:
        return emit(False, "adapt evidence sha mismatch")

    adapter = result.get("adapter") or {}
    if not isinstance(adapter, dict):
        return emit(False, "adapter 必须是对象")
    key = adapter.get("key")
    if not key:
        return emit(False, "adapter.key missing")
    src = adapter.get("source")
    if src not in {"builtin", "added"}:
        return emit(False, f"adapter.source 只能是 builtin/added，收到 {src!r}")
    code = adapter.get("code_path")
    if not code:
        return emit(False, "adapter.code_path missing")
    cp = Path(code)
    if not cp.is_absolute():
        cand = workdir / "msmodelslim" / cp
        cp = cand if cand.exists() else workdir / cp
    if not cp.exists():
        return emit(False, f"adapter code_path missing: {cp}")
    if not adapter.get("registered"):
        return emit(False, "adapter 还没注册到 config.ini")

    from msmodelslim.model import interface_hub
    from msmodelslim.model.plugin_factory.plugin_model_factory import PluginModelFactory

    model_type = goal.get("model_type")
    if not model_type:
        return emit(False, "goal model_type missing")
    if model_type not in PluginModelFactory._get_model_map():
        return emit(False, f"model_type not registered: {model_type!r}")
    try:
        ad = PluginModelFactory().create(
            model_type=model_type,
            model_path=Path(model_path),
            trust_remote_code=bool(goal.get("trust_remote_code", False)),
        )
    except Exception as exc:  # noqa: BLE001
        return emit(False, f"adapter load failed: {exc}")
    for name in result.get("protocols") or []:
        proto = getattr(interface_hub, name, None)
        if proto is None:
            return emit(False, f"protocol unknown: {name}")
        if not isinstance(ad, proto):
            return emit(False, f"protocol not implemented: {name}")
    return emit(True, f"adapter ok; key={key}; source={src}; protocols={result.get('protocols') or []}")


if __name__ == "__main__":
    raise SystemExit(main())
