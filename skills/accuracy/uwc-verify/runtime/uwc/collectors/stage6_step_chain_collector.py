# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# MindStudio is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------

"""Stage 6 collector: dump weights around the training-step offload/resume path.

The collector is intentionally independent from the weight-transfer stages.  It
answers one question only: after the optimizer update, does moving the engine
weights to CPU and back change any weight value?

Snapshot points (the names are stable and consumed by ``uwc_step_chain.py``):

``A_pre_offload``
    Immediately after ``optimizer_step`` returns.
``A_offload``
    Immediately after ``engine.to("cpu")`` returns.
``B_resume``
    Immediately after ``engine.to("npu"/"cuda")`` returns.

A collector failure must never break training; every exception is converted to
a ``[UWC] WARNING`` log line.
"""

from __future__ import annotations

from pathlib import Path

from ..common import (
    ensure_dir,
    get_dump_dir,
    get_rank,
    get_step,
    is_main_rank,
    log,
    log_warning,
    save_pt,
    sync_device,
    to_cpu,
    write_json,
)

POINTS = ("A_pre_offload", "A_offload", "B_resume")


def _torch():
    import torch

    return torch


def _normalise_exported(result):
    """Accept dict / list[(name, tensor)] / generator returns."""
    if result is None:
        return {}
    if isinstance(result, tuple):
        # veRL often returns ``(params, peft_config)``.
        result = result[0]
    if isinstance(result, dict):
        return dict(result)
    if hasattr(result, "items"):
        return dict(result.items())
    return {str(name): tensor for name, tensor in result}


def _export_state_dict(engine) -> dict:
    """Best-effort export of the engine weights, without changing their device."""
    errors = []

    if hasattr(engine, "get_per_tensor_param"):
        try:
            exported = _normalise_exported(engine.get_per_tensor_param())
            if exported:
                return exported
        except Exception as exc:  # pragma: no cover - depends on veRL runtime
            errors.append(f"get_per_tensor_param: {exc}")

    for attribute in ("module", "model", "module_engine", "engine"):
        owner = getattr(engine, attribute, None)
        if owner is None or not hasattr(owner, "state_dict"):
            continue
        try:
            exported = dict(owner.state_dict())
            if exported:
                return exported
        except Exception as exc:  # pragma: no cover - device/offload specific
            errors.append(f"{attribute}.state_dict: {exc}")

    if hasattr(engine, "state_dict"):
        try:
            exported = dict(engine.state_dict())
            if exported:
                return exported
        except Exception as exc:  # pragma: no cover
            errors.append(f"engine.state_dict: {exc}")

    if errors:
        log_warning("stage6 cannot export weights: " + "; ".join(errors))
    return {}


def snapshot(engine) -> dict:
    """Return a CPU copy of every tensor in the engine state."""
    exported = _export_state_dict(engine)
    if not exported:
        return {}
    sync_device()
    result = {}
    for name, tensor in exported.items():
        if tensor is None:
            continue
        try:
            if not hasattr(tensor, "detach"):
                continue
            result[str(name)] = to_cpu(tensor)
        except Exception as exc:  # pragma: no cover - exotic tensor types
            log_warning(f"stage6 skip {name}: {exc}")
    return result


def collect(engine, point: str, dump_dir=None, step=None) -> str | None:
    """Save one weight snapshot for ``point``; return its path."""
    if point not in POINTS:
        raise ValueError(f"unknown step-chain point: {point}")
    if not is_main_rank():
        return None
    step = get_step() if step is None else int(step)
    dump_dir = Path(dump_dir) if dump_dir else get_dump_dir()
    state = snapshot(engine)
    if not state:
        log_warning(f"stage6 {point}: no tensors captured")
        return None
    out_dir = ensure_dir(dump_dir / "stage6_step_chain")
    out_path = out_dir / f"{point}_step{step}_rank{get_rank()}.pt"
    save_pt(out_path, state, _torch())
    write_json(
        out_path.with_suffix(".json"),
        {
            "schema": "uwc-step-chain-snapshot/v1",
            "point": point,
            "step": step,
            "rank": get_rank(),
            "keys": len(state),
            "path": str(out_path),
        },
    )
    log(f"stage6 {point} saved to {out_path}, keys={len(state)}")
    return str(out_path)
