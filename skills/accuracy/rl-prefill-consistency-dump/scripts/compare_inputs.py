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

"""Deep input consistency check for training vs inference dumps.

Stage 4/7 of ``rl-prefill-consistency-dump`` already aligns the token sequence
and removes padding.  This script goes one level deeper and checks the tensors
that actually enter the model:

- token ids (``input_ids`` / ``token_ids`` / ``tokens``);
- attention / loss / response masks;
- position ids;
- embedding output (``inputs_embeds`` / ``embedding``);
- first-layer input (``first_layer_input`` / ``layer0_input`` / ...);
- non-tensor metadata such as ``request_id``, ``sample_id``,
  ``image_token_id`` and processor settings.

Inputs can be one ``.pt``/``.safetensors`` file, a directory of such files, or
per-rank files.  For per-rank files the same key is deduplicated and reported.

Usage::

    python scripts/compare_inputs.py --train train_inputs.pt --infer infer_inputs.pt

Exit codes: ``0`` pass, ``1`` numerical/text mismatch, ``2`` missing/parse error.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_CATEGORY_ALIASES = (
    ("tokens", ("input_ids", "token_ids", "prompt_ids", "tokens")),
    ("attention_mask", ("attention_mask", "attention_masks", "attn_mask")),
    ("loss_mask", ("loss_mask", "response_mask", "valid_mask")),
    ("position_ids", ("position_ids", "positions", "position_id")),
    ("embedding", ("inputs_embeds", "input_embeds", "embeddings", "embedding")),
    (
        "first_layer_input",
        (
            "first_layer_input",
            "layer0_input",
            "layer_0_input",
            "first_hidden",
            "input_layernorm_input",
            "hidden_states_0",
        ),
    ),
)
_EXACT_CATEGORIES = {"tokens", "attention_mask", "loss_mask", "position_ids"}


def _torch():
    import torch

    return torch


def _load_file(path: Path):
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return dict(load_file(str(path), device="cpu"))
    torch = _torch()
    try:
        payload = torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception:
        payload = torch.load(str(path), map_location="cpu", weights_only=False)
    if isinstance(payload, dict):
        return dict(payload)
    if isinstance(payload, (list, tuple)):
        return {str(name): value for name, value in payload}
    return {path.stem: payload}


def load_inputs(root: str | Path):
    """Return ``(tensors, metadata, duplicates)`` from a file or directory."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"input dump not found: {root}")
    files = [root] if root.is_file() else sorted(root.rglob("*.pt")) + sorted(root.rglob("*.safetensors"))
    tensors = {}
    metadata = {}
    duplicates = []
    for path in files:
        payload = _load_file(path)
        for name, value in payload.items():
            if isinstance(value, dict) and name in {"inputs", "input", "metadata", "meta"}:
                for sub_name, sub_value in value.items():
                    key = f"{name}.{sub_name}"
                    if hasattr(sub_value, "detach"):
                        if key in tensors:
                            duplicates.append(key)
                        else:
                            tensors[key] = sub_value
                    else:
                        metadata[key] = sub_value
                continue
            if hasattr(value, "detach"):
                if name in tensors:
                    duplicates.append(str(name))
                else:
                    tensors[str(name)] = value
            else:
                metadata[str(name)] = value
    return tensors, metadata, duplicates


def category_of(key: str) -> str | None:
    lower = key.lower()
    for category, aliases in _CATEGORY_ALIASES:
        for alias in aliases:
            if lower == alias or lower.endswith("." + alias):
                return category
    return None


def select_groups(tensors: dict) -> dict:
    groups = {}
    for key in sorted(tensors):
        category = category_of(key)
        if category is None:
            continue
        groups.setdefault(category, []).append((key, tensors[key]))
    return groups


def _first_mismatch(left, right) -> int | None:
    if list(left.shape) != list(right.shape):
        return None
    mismatch = (left != right).reshape(-1)
    indices = mismatch.nonzero().flatten()
    return int(indices[0].item()) if indices.numel() else None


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


def compare_exact(left, right) -> dict:
    result = {
        "shape_train": list(left.shape),
        "shape_infer": list(right.shape),
        "status": "MISMATCH",
    }
    if list(left.shape) != list(right.shape):
        result["status"] = "SHAPE_DIFF"
        return result
    if _bitwise_equal(left, right):
        result.update(status="EXACT", first_mismatch_index=None)
        return result
    result["first_mismatch_index"] = _first_mismatch(left, right)
    return result


def compare_float(left, right, atol: float, rtol: float, exact: bool) -> dict:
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
    # Promote to float64 so float64 inputs keep their precision and smaller
    # dtypes are represented exactly in the difference/statistics.
    a = left.detach().double().reshape(-1)
    b = right.detach().double().reshape(-1)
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
        # Element-wise tolerance, matching torch.allclose:
        # |train - infer| <= atol + rtol * |infer|.
        allowed = atol + rtol * b[finite].abs()
        tolerance = float(allowed.max().item())
        within_tolerance = bool((diff <= allowed).all().item())
    else:
        max_abs = 0.0
        mean_abs = 0.0
        tolerance = atol
        within_tolerance = True
    if _bitwise_equal(left.detach(), right.detach()):
        status = "EXACT"
    elif exact:
        status = "MISMATCH"
    elif within_tolerance:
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


def _values_equal(left, right) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    return left == right


def compare_inputs(
    train: str | Path,
    infer: str | Path,
    atol: float = 1e-3,
    rtol: float = 0.0,
    exact: bool = False,
    name_map: dict | None = None,
    strict: bool = False,
) -> dict:
    train_tensors, train_meta, train_dups = load_inputs(train)
    infer_tensors, infer_meta, infer_dups = load_inputs(infer)
    train_groups = select_groups(train_tensors)
    infer_groups = select_groups(infer_tensors)

    items = []
    for category in sorted(set(train_groups) | set(infer_groups)):
        train_entries = train_groups.get(category, [])
        infer_entries = infer_groups.get(category, [])
        if name_map:
            infer_by_key = {key: tensor for key, tensor in infer_entries}
            paired = []
            used = set()
            for train_key, train_tensor in train_entries:
                infer_key = name_map.get(train_key)
                if infer_key and infer_key in infer_by_key:
                    paired.append((train_key, train_tensor, infer_key, infer_by_key[infer_key]))
                    used.add(infer_key)
                else:
                    paired.append((train_key, train_tensor, None, None))
            extra = [(key, tensor) for key, tensor in infer_entries if key not in used]
        else:
            paired = []
            for index, (train_key, train_tensor) in enumerate(train_entries):
                if index < len(infer_entries):
                    infer_key, infer_tensor = infer_entries[index]
                    paired.append((train_key, train_tensor, infer_key, infer_tensor))
                else:
                    paired.append((train_key, train_tensor, None, None))
            extra = infer_entries[len(train_entries) :]

        for train_key, train_tensor, infer_key, infer_tensor in paired:
            if infer_key is None:
                items.append(
                    {
                        "category": category,
                        "train_key": train_key,
                        "infer_key": None,
                        "status": "MISSING",
                    }
                )
                continue
            if category in _EXACT_CATEGORIES:
                comparison = compare_exact(train_tensor, infer_tensor)
            else:
                comparison = compare_float(train_tensor, infer_tensor, atol=atol, rtol=rtol, exact=exact)
            items.append(
                {
                    "category": category,
                    "train_key": train_key,
                    "infer_key": infer_key,
                    **comparison,
                }
            )
        for infer_key, _ in extra:
            items.append(
                {
                    "category": category,
                    "train_key": None,
                    "infer_key": infer_key,
                    "status": "EXTRA",
                }
            )

    metadata_items = []
    for key in sorted(set(train_meta) | set(infer_meta)):
        if key not in train_meta or key not in infer_meta:
            metadata_items.append(
                {
                    "key": key,
                    "status": "MISSING_SIDE",
                    "train_present": key in train_meta,
                    "infer_present": key in infer_meta,
                }
            )
            continue
        equal = _values_equal(train_meta[key], infer_meta[key])
        metadata_items.append(
            {
                "key": key,
                "status": "EXACT" if equal else "DIFF",
                "train": train_meta[key],
                "infer": infer_meta[key],
            }
        )

    failed = [item for item in items if item["status"] in {"MISMATCH", "SHAPE_DIFF", "NONFINITE"}]
    failed += [item for item in metadata_items if item["status"] == "DIFF"]
    missing = [item for item in items if item["status"] in {"MISSING", "EXTRA"}]
    missing += [item for item in metadata_items if item["status"] == "MISSING_SIDE"]
    if failed or (strict and missing):
        overall = "fail"
    elif missing:
        overall = "partial"
    else:
        overall = "pass"

    return {
        "schema": "input-compare/v1",
        "train": str(train),
        "infer": str(infer),
        "thresholds": {"atol": atol, "rtol": rtol, "exact": exact, "strict": strict},
        "duplicate_keys": {"train": sorted(set(train_dups)), "infer": sorted(set(infer_dups))},
        "items": items,
        "metadata_items": metadata_items,
        "overall": {
            "status": overall,
            "checked": len(items),
            "mismatch": len(failed),
            "missing": len(missing),
        },
    }


def render_markdown(report: dict) -> str:
    lines = [
        "# 训推输入一致性对比",
        "",
        f"- 训练侧: `{report['train']}`",
        f"- 推理侧: `{report['infer']}`",
        f"- 总状态: **{report['overall']['status']}**",
        f"- 阈值: {report['thresholds']}",
        "",
        "| 类别 | 训练 key | 推理 key | 状态 | 首个不一致下标 | cosine | max_abs |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for item in report["items"]:
        lines.append(
            "| {category} | `{train}` | `{infer}` | {status} | {index} | {cos} | {max_abs} |".format(
                category=item["category"],
                train=item["train_key"] or "-",
                infer=item["infer_key"] or "-",
                status=item["status"],
                index=item.get("first_mismatch_index", "-") if item.get("first_mismatch_index") is not None else "-",
                cos="-" if item.get("cosine") is None else f"{item['cosine']:.6f}",
                max_abs="-" if item.get("max_abs") is None else f"{item['max_abs']:.6g}",
            )
        )
    if report["metadata_items"]:
        lines += ["", "## 元数据", "", "| key | 状态 | 训练侧 | 推理侧 |", "|---|---|---|---|"]
        for item in report["metadata_items"]:
            lines.append(
                f"| `{item['key']}` | {item['status']} | {item.get('train', '-')} | {item.get('infer', '-')} |"
            )
    lines += [
        "",
        "## 怎么读",
        "",
        "- `tokens/mask/position_ids` 必须逐位一致；`first_mismatch_index` 是第一处不同的扁平下标。",
        "- `embedding/first_layer_input` 用 `EXACT/CLOSE/MISMATCH` 分级；`CLOSE` 不等于文本一致，但通常在舍入范围内。",
        "- `MISSING/EXTRA` 说明两侧覆盖的 key 数不同，先补采集或确认别名，不要把“没比到”当成“一致”。",
        "- 元数据 `request_id/sample_id/image_token_id/processor` 不一致时，优先怀疑样本或预处理对错，而不是模型计算。",
    ]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, help="training-side input file or directory")
    parser.add_argument("--infer", required=True, help="inference-side input file or directory")
    parser.add_argument("--out", default="input_compare_report.json")
    parser.add_argument("--atol", type=float, default=1e-3)
    parser.add_argument("--rtol", type=float, default=0.0)
    parser.add_argument("--exact", action="store_true", help="require bitwise equality for float tensors")
    parser.add_argument("--name-map", help="JSON mapping train key -> infer key")
    parser.add_argument("--strict", action="store_true", help="treat missing/extra keys as failure")
    args = parser.parse_args(argv)

    name_map = None
    if args.name_map:
        try:
            name_map = json.loads(Path(args.name_map).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            print(f"ERROR: failed to read --name-map {args.name_map}: {exc}", file=sys.stderr)
            return 2
        if not isinstance(name_map, dict):
            print("ERROR: --name-map must be a JSON object", file=sys.stderr)
            return 2

    try:
        report = compare_inputs(
            args.train,
            args.infer,
            atol=args.atol,
            rtol=args.rtol,
            exact=args.exact,
            name_map=name_map,
            strict=args.strict,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    out = Path(args.out)
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        out.with_suffix(".md").write_text(render_markdown(report), encoding="utf-8")
    except OSError as exc:
        print(f"ERROR: failed to write report: {exc}", file=sys.stderr)
        return 2
    print(f"report: {out}")
    print(f"markdown: {out.with_suffix('.md')}")
    print(f"status: {report['overall']['status']}")
    if report["overall"]["status"] == "fail":
        return 1
    if report["overall"]["status"] == "partial":
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
