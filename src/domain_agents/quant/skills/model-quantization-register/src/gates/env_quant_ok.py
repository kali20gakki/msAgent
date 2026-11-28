#!/usr/bin/env python3
"""ENV_QUANT 成功门禁：自己跑命令/查设备/算磁盘。

stdin: AGFSM payload; stdout: 最后一行 {pass, reason, verdict}
生产模式（有 run_id）必须 full check；gate-test 用例无 run_id 时只判 observation。
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

from biz import goal as _goal  # noqa: E402


def emit(passed: bool, reason: str) -> int:
    print(json.dumps({"pass": passed, "reason": reason,
                      "verdict": {"gate_pass": passed}}, ensure_ascii=False))
    return 0


def ctx(payload: dict) -> dict:
    state = payload.get("state") or {}
    goal = _goal(payload)
    return state.get("context") or {}


def main() -> int:
    payload = json.load(sys.stdin)
    obs = payload.get("observation") or {}
    goal = _goal(payload)
    gate = payload.get("gate") or {}
    if not payload.get("run_id"):
        return emit(obs.get("status") == "ok" and not obs.get("state_failure"),
                    f"status={obs.get('status')!r}")

    if obs.get("status") != "ok" or obs.get("state_failure"):
        return emit(False, f"observation not ok: {obs.get('status')!r}")

    c = ctx(payload)
    raw_work = c.get("workdir")
    if not raw_work:
        return emit(False, "workdir missing")
    workdir = Path(raw_work).resolve()
    raw_model = obs.get("model_path") or goal.get("model_path")
    if not raw_model:
        return emit(False, "model_path missing")
    model = Path(raw_model)
    if not model.is_absolute():
        model = (workdir / model).resolve()
    else:
        model = model.resolve()
    if not model.exists():
        return emit(False, f"model_path missing: {model}")

    src = workdir / "msmodelslim"
    if not src.is_dir():
        return emit(False, f"msmodelslim source missing: {src}")
    if not any((src / name).exists() for name in ("setup.py", "install.sh", "pyproject.toml")):
        return emit(False, f"msmodelslim source looks incomplete: {src}")

    try:
        help_proc = subprocess.run(["msmodelslim", "--help"], cwd=str(workdir),
                                   capture_output=True, text=True, timeout=60)
    except Exception as exc:  # noqa: BLE001
        return emit(False, f"msmodelslim --help failed: {exc}")
    if help_proc.returncode != 0:
        return emit(False, f"msmodelslim --help exit={help_proc.returncode}")

    device_type = obs.get("device_type") or goal.get("device_type")
    if device_type == "npu":
        indices = obs.get("device_indices") or goal.get("device_indices") or []
        try:
            npu = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, timeout=30)
        except FileNotFoundError:
            return emit(False, "npu-smi not found")
        except Exception as exc:  # noqa: BLE001
            return emit(False, f"npu-smi failed: {exc}")
        if npu.returncode != 0:
            return emit(False, f"npu-smi exit={npu.returncode}")
        visible = {int(x) for x in re.findall(r"^\|\s*(\d+)\s+", npu.stdout or "", re.M)}
        missing = [int(i) for i in indices if int(i) not in visible]
        if missing:
            return emit(False, f"device unavailable: {missing}")

    size = 0
    for p in model.rglob("*"):
        if not p.is_file():
            continue
        # 跳过大目录缓存（如 megatron_cache），它们不是量化所需的基础权重
        if any("cache" in part.lower() for part in p.parts):
            continue
        size += p.stat().st_size
    if size <= 0:
        return emit(False, "base model dir empty")
    free = shutil.disk_usage(workdir).free
    if free < size:
        return emit(False, f"disk_low free={free} model={size}")
    return emit(True, f"env ok; free={free}; model={size}")


if __name__ == "__main__":
    raise SystemExit(main())
