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

"""Quick LayerNorm / RMSNorm layer-by-layer comparison for two dumps.

This is a narrow shortcut for the most common first question in a train/infer
consistency investigation:

    "从第几层的 LayerNorm 开始不一样？"

It does not replace ``analyze_dump_boundaries.py`` or the semantic-boundary
mapping.  It scans both dumps for LayerNorm-like tensor names, aligns them by
layer index and norm kind, and reports cosine / max-abs / mean-abs per layer.

Supported inputs:

- one ``.pt``/``.safetensors`` file containing ``{name: tensor}``;
- a directory containing such files (recursively);
- a directory of per-rank files with identical keys (first copy wins, duplicates
  are reported).

Usage::

    python scripts/compare_layernorm.py \
      --train /path/to/train_dump --infer /path/to/infer_dump \
      --out layernorm_report.json

Exit codes: ``0`` pass, ``1`` numerical mismatch, ``2`` missing/parse error.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

_LAYER_RE = re.compile(r"(?:layers?|decoder\.layers|h)[._](\d+)", re.IGNORECASE)

_NORM_KINDS = (
    ("input_layernorm", "input"),
    ("input_layer_norm", "input"),
    ("post_attention_layernorm", "post_attention"),
    ("post_attention_layer_norm", "post_attention"),
    ("final_layernorm", "final"),
    ("final_layer_norm", "final"),
    ("q_layernorm", "q"),
    ("q_norm", "q"),
    ("k_layernorm", "k"),
    ("k_norm", "k"),
)


def _torch():
    import torch

    return torch


def _load_file(path: Path) -> dict:
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return dict(load_file(str(path), device="cpu"))

    torch = _torch()
    try:
        payload = torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception:
        payload = torch.load(str(path), map_location="cpu", weights_only=False)

    if isinstance(payload, dict):
        return {str(name): tensor for name, tensor in payload.items()}
    if isinstance(payload, (list, tuple)):
        return {str(name): tensor for name, tensor in payload}
    return {path.stem: payload}


def load_tensors(root: str | Path) -> tuple[dict, list[str]]:
    """Load all tensors under ``root``; return ``(tensors, duplicate_keys)``."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"dump not found: {root}")
    files = [root] if root.is_file() else sorted(root.rglob("*.pt")) + sorted(root.rglob("*.safetensors"))
    tensors = {}
    duplicates = []
    for path in files:
        payload = _load_file(path)
        for name, tensor in payload.items():
            if name in tensors:
                duplicates.append(name)
                continue
            tensors[name] = tensor
    return tensors, duplicates


def norm_kind(key: str) -> str | None:
    lower = key.lower()
    for marker, kind in _NORM_KINDS:
        if marker in lower:
            return kind
    if "layernorm" in lower or "layer_norm" in lower:
        return "other"
    if lower.endswith(".norm.weight") or lower.endswith(".norm.bias"):
        return "final"
    return None


def layer_index(key: str) -> int | None:
    match = _LAYER_RE.search(key)
    if match:
        return int(match.group(1))
    kind = norm_kind(key)
    if kind == "final":
        return 10**9
    return None


def select_norms(tensors: dict) -> dict:
    """Return ``{(layer, kind, occurrence): (key, tensor)}``."""
    grouped = {}
    for key in sorted(tensors):
        kind = norm_kind(key)
        if kind is None:
            continue
        layer = layer_index(key)
        if layer is None:
            continue
        grouped.setdefault((layer, kind), []).append((key, tensors[key]))
    result = {}
    for (layer, kind), entries in grouped.items():
        for occurrence, (key, tensor) in enumerate(entries):
            result[(layer, kind, occurrence)] = (key, tensor)
    return result


def _bitwise_equal(left, right) -> bool:
    torch = _torch()
    if list(left.shape) != list(right.shape):
        return False
    if not left.is_floating_point():
        return bool(torch.equal(left, right))
    nan_left = torch.isnan(left)
    nan_right = torch.isnan(right)
    if not torch.equal(nan_left, nan_right):
        return False
    finite = ~(nan_left | nan_right)
    return bool(torch.equal(left[finite], right[finite]))


def _cosine(left, right) -> float:
    torch = _torch()
    a = left.detach().double().reshape(-1)
    b = right.detach().double().reshape(-1)
    if a.numel() != b.numel():
        return float("nan")
    denominator = float(a.norm().item()) * float(b.norm().item())
    if denominator == 0.0:
        return 1.0 if torch.equal(a, b) else 0.0
    return float(torch.dot(a, b).item() / denominator)


def compare_tensor(left, right, atol: float, rtol: float, exact: bool) -> dict:
    torch = _torch()
    result = {
        "shape_train": list(left.shape),
        "shape_infer": list(right.shape),
        "dtype_train": str(left.dtype),
        "dtype_infer": str(right.dtype),
        "cosine": None,
        "max_abs": None,
        "mean_abs": None,
        "status": "MISMATCH",
    }
    if list(left.shape) != list(right.shape):
        result["status"] = "SHAPE_DIFF"
        return result

    a = left.detach().float().reshape(-1)
    b = right.detach().float().reshape(-1)
    if a.numel() == 0:
        result.update(status="EXACT", cosine=1.0, max_abs=0.0, mean_abs=0.0)
        return result

    nan_a = torch.isnan(a)
    nan_b = torch.isnan(b)
    if not torch.equal(nan_a, nan_b):
        result["status"] = "NONFINITE"
        return result
    finite = ~(nan_a | nan_b)
    if finite.any():
        diff = (a[finite] - b[finite]).abs()
        max_abs = float(diff.max().item())
        mean_abs = float(diff.mean().item())
        reference = max(float(a[finite].abs().max().item()), float(b[finite].abs().max().item()))
        tolerance = atol + rtol * reference
    else:
        diff = a.new_empty(0)
        max_abs = 0.0
        mean_abs = 0.0
        tolerance = atol

    bitwise = _bitwise_equal(left.detach(), right.detach())
    if bitwise:
        status = "EXACT"
    elif exact:
        status = "MISMATCH"
    elif max_abs <= tolerance:
        status = "CLOSE"
    else:
        status = "MISMATCH"

    result.update(
        cosine=_cosine(left, right),
        max_abs=max_abs,
        mean_abs=mean_abs,
        status=status,
        tolerance=tolerance,
    )
    return result


def _align_norms(train_norms: dict, infer_norms: dict, name_map: dict | None):
    """Align norms with additive ``name_map`` and same-name/structural fallback.

    ``name_map`` only overrides the nodes it explicitly lists.  Every other node
    still falls back to the same full key, then to ``(layer, kind, occurrence)``.
    Mapping entries that cannot be applied are reported instead of silently
    making the remaining nodes look MISSING/EXTRA.
    """
    infer_by_key = {value[0]: value[1] for value in infer_norms.values()}
    provided = dict(name_map or {})
    mapped = {}
    used_infer_keys = set()
    applied = []
    unused = []

    # Pass 1: explicit mapping wins.
    for key, (train_key, train_tensor) in train_norms.items():
        if train_key not in provided:
            continue
        infer_key = provided[train_key]
        if infer_key not in infer_by_key:
            unused.append(
                {
                    "train_key": train_key,
                    "infer_key": infer_key,
                    "reason": "infer key is not a recognized LayerNorm node",
                }
            )
            continue
        if infer_key in used_infer_keys:
            unused.append(
                {
                    "train_key": train_key,
                    "infer_key": infer_key,
                    "reason": "infer key already used by another mapping",
                }
            )
            continue
        mapped[key] = (train_key, infer_key, train_tensor, infer_by_key[infer_key])
        used_infer_keys.add(infer_key)
        applied.append({"train_key": train_key, "infer_key": infer_key})

    # Pass 2: every node not covered by the map still gets aligned.
    for key, (train_key, train_tensor) in train_norms.items():
        if key in mapped:
            continue
        if train_key in infer_by_key and train_key not in used_infer_keys:
            mapped[key] = (train_key, train_key, train_tensor, infer_by_key[train_key])
            used_infer_keys.add(train_key)
            continue
        if key in infer_norms:
            infer_key, infer_tensor = infer_norms[key]
            if infer_key not in used_infer_keys:
                mapped[key] = (train_key, infer_key, train_tensor, infer_tensor)
                used_infer_keys.add(infer_key)

    train_keys = {value[0] for value in train_norms.values()}
    recorded = {(item["train_key"], item["infer_key"]) for item in unused}
    for train_key, infer_key in provided.items():
        if train_key not in train_keys and (train_key, infer_key) not in recorded:
            unused.append(
                {
                    "train_key": train_key,
                    "infer_key": infer_key,
                    "reason": "train key not found",
                }
            )

    return mapped, {"provided": provided, "applied": applied, "unused": unused}


def compare_dumps(
    train: str | Path,
    infer: str | Path,
    atol: float = 1e-3,
    rtol: float = 0.0,
    exact: bool = False,
    name_map: dict | None = None,
) -> dict:
    train_tensors, train_dups = load_tensors(train)
    infer_tensors, infer_dups = load_tensors(infer)
    train_norms = select_norms(train_tensors)
    infer_norms = select_norms(infer_tensors)
    mapped, name_map_info = _align_norms(train_norms, infer_norms, name_map)

    items = []
    matched_infer_keys = {value[1] for value in mapped.values()}
    for key in sorted(train_norms):
        layer, kind, occurrence = key
        if key not in mapped:
            items.append(
                {
                    "layer": layer,
                    "kind": kind,
                    "occurrence": occurrence,
                    "train_key": train_norms[key][0],
                    "infer_key": None,
                    "status": "MISSING",
                }
            )
            continue
        train_key, infer_key, train_tensor, infer_tensor = mapped[key]
        item = {
            "layer": layer,
            "kind": kind,
            "occurrence": occurrence,
            "train_key": train_key,
            "infer_key": infer_key,
            **compare_tensor(train_tensor, infer_tensor, atol=atol, rtol=rtol, exact=exact),
        }
        items.append(item)

    extra = []
    for key, (infer_key, _) in sorted(infer_norms.items()):
        if infer_key not in matched_infer_keys:
            extra.append(
                {
                    "layer": key[0],
                    "kind": key[1],
                    "occurrence": key[2],
                    "infer_key": infer_key,
                    "status": "EXTRA",
                }
            )

    failed = [item for item in items if item["status"] in {"MISMATCH", "SHAPE_DIFF", "NONFINITE"}]
    missing = [item for item in items if item["status"] == "MISSING"]
    if failed:
        overall = "fail"
    elif missing or extra:
        overall = "partial"
    else:
        overall = "pass"

    first_divergence = None
    diverged_layers = [item["layer"] for item in failed if item["layer"] < 10**9]
    if diverged_layers:
        first_divergence = min(diverged_layers)

    return {
        "schema": "layernorm-compare/v1",
        "train": str(train),
        "infer": str(infer),
        "thresholds": {"atol": atol, "rtol": rtol, "exact": exact},
        "duplicate_keys": {"train": sorted(set(train_dups)), "infer": sorted(set(infer_dups))},
        "name_map": name_map_info,
        "items": items,
        "extra": extra,
        "first_divergence_layer": first_divergence,
        "overall": {
            "status": overall,
            "matched": len(items) - len(missing),
            "exact": sum(1 for item in items if item["status"] == "EXACT"),
            "close": sum(1 for item in items if item["status"] == "CLOSE"),
            "mismatch": len(failed),
            "missing": len(missing),
            "extra": len(extra),
        },
    }


def render_markdown(report: dict) -> str:
    lines = [
        "# LayerNorm 逐层对比",
        "",
        f"- 训练侧: `{report['train']}`",
        f"- 推理侧: `{report['infer']}`",
        f"- 总状态: **{report['overall']['status']}**",
        f"- 首个异常层: {report['first_divergence_layer']}",
        "",
        "| 层 | 类型 | 训练 key | 推理 key | 状态 | cosine | max_abs | mean_abs |",
        "|---:|---|---|---|---|---:|---:|---:|",
    ]
    for item in report["items"]:
        lines.append(
            "| {layer} | {kind} | `{train}` | `{infer}` | {status} | {cos} | {max_abs} | {mean_abs} |".format(
                layer=item["layer"],
                kind=item["kind"],
                train=item["train_key"],
                infer=item["infer_key"] or "-",
                status=item["status"],
                cos="-" if item.get("cosine") is None else f"{item['cosine']:.6f}",
                max_abs="-" if item.get("max_abs") is None else f"{item['max_abs']:.6g}",
                mean_abs="-" if item.get("mean_abs") is None else f"{item['mean_abs']:.6g}",
            )
        )
    if report["extra"]:
        lines += ["", "## 仅推理侧存在", ""]
        lines += [f"- 层 {item['layer']} / {item['kind']}: `{item['infer_key']}`" for item in report["extra"]]
    name_map = report.get("name_map") or {}
    if name_map.get("unused"):
        lines += ["", "## 未使用的 name_map 项", ""]
        lines += [
            f"- `{item['train_key']}` -> `{item['infer_key']}`：{item['reason']}"
            for item in name_map["unused"]
        ]
    if name_map.get("provided"):
        lines += [
            "",
            f"name_map 应用 {len(name_map.get('applied', []))} 项，"
            f"未使用 {len(name_map.get('unused', []))} 项。",
        ]
    lines += [
        "",
        "## 怎么读",
        "",
        "- `EXACT`：逐位一致；`CLOSE`：在 atol/rtol 内但不是逐位一致；`MISMATCH`：超出阈值。",
        "- `first_divergence_layer` 只统计真实数值差异；`MISSING`/`EXTRA` 只说明覆盖不完整。",
        "- 如果首个异常层之前全部 EXACT/CLOSE，优先查这一层的输入、权重和算子实现，而不是下游。",
        "- 该脚本只比 LayerNorm 类节点；完整语义边界、融合算子和打桩隔离仍用 `analyze_dump_boundaries.py`。",
    ]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, help="training-side dump file or directory")
    parser.add_argument("--infer", required=True, help="inference-side dump file or directory")
    parser.add_argument("--out", default="layernorm_report.json")
    parser.add_argument("--atol", type=float, default=1e-3)
    parser.add_argument("--rtol", type=float, default=0.0)
    parser.add_argument("--exact", action="store_true", help="require bitwise equality")
    parser.add_argument("--name-map", help="JSON mapping train key -> infer key")
    args = parser.parse_args(argv)

    name_map = None
    if args.name_map:
        name_map = json.loads(Path(args.name_map).read_text(encoding="utf-8"))
        if not isinstance(name_map, dict):
            print("ERROR: --name-map must be a JSON object", file=sys.stderr)
            return 2

    try:
        report = compare_dumps(
            args.train,
            args.infer,
            atol=args.atol,
            rtol=args.rtol,
            exact=args.exact,
            name_map=name_map,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    out.with_suffix(".md").write_text(render_markdown(report), encoding="utf-8")
    print(f"report: {out}")
    print(f"markdown: {out.with_suffix('.md')}")
    print(f"status: {report['overall']['status']}, first_divergence_layer={report['first_divergence_layer']}")
    if report["overall"]["status"] == "fail":
        return 1
    if report["overall"]["status"] == "partial":
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
