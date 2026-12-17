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

"""Normalize CP shards or packed sequences into one logical token layout.

The analyzer compares tensors by logical token order.  CP and sequence packing
break that order:

- CP zigzag: rank ``r`` holds chunk ``r`` and chunk ``2*cp-1-r`` of every
  sequence; naive concatenation gives a plausible-looking but wrong order.
- CP contiguous: rank ``r`` holds one contiguous slice per sequence.
- seq pack: several sequences are concatenated into one packed tensor; this
  script restores the segment boundaries and rebuilds recognized pack-aware
  tensors: ``position_ids`` are reset per sequence and a 2D
  ``attention_mask`` of shape ``[total, total]`` becomes block-diagonal.
  Other token-major tensors are split along the token dimension only.

This script reads ``rank_*/meta.json`` and ``rank_*/dump.pt`` (or per-key files),
restores the logical layout, and writes ``normalized/dump.pt`` plus a manifest.
The existing ``analyze_dump_boundaries.py`` / ``compare_layernorm.py`` can then
consume the normalized tensors.

Expected meta fields (aliases accepted)::

    {
      "cp_size": 2, "cp_rank": 0, "layout": "zigzag",
      "seqlens": [512, 512]
    }

``cu_seqlens`` is also accepted and converted to lengths.  For ``mode=pack``,
one packed tensor is split into per-sequence files under ``normalized/segments``.

Usage::

    python scripts/normalize_parallel_layout.py --dump-dir /path/to/dump
    python scripts/normalize_parallel_layout.py --dump-dir /path/to/dump --mode pack
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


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


def _rank_number(path: Path) -> int:
    match = re.search(r"rank[_-]?(\d+)", path.name)
    return int(match.group(1)) if match else 0


def _is_under(path: Path, directory: Path | None) -> bool:
    if directory is None:
        return False
    try:
        path.resolve().relative_to(directory.resolve())
        return True
    except ValueError:
        return False


def _load_meta(rank_dir: Path, exclude_dir: Path | None = None) -> dict:
    for name in ("meta.json", "metadata.json", "parallel.json"):
        path = rank_dir / name
        if path.is_file() and not _is_under(path, exclude_dir):
            return json.loads(path.read_text(encoding="utf-8"))
    for path in sorted(rank_dir.rglob("*meta*.json")):
        if _is_under(path, exclude_dir):
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(payload, dict):
            return payload
    return {}


def _load_tensors(rank_dir: Path, exclude_dir: Path | None = None):
    tensors = {}
    duplicates = []
    files = sorted(rank_dir.rglob("*.pt")) + sorted(rank_dir.rglob("*.safetensors"))
    files = [path for path in files if not _is_under(path, exclude_dir)]
    for path in files:
        payload = _load_file(path)
        for name, value in payload.items():
            if not hasattr(value, "detach"):
                continue
            if name in tensors:
                duplicates.append(str(name))
                continue
            tensors[str(name)] = value
    return tensors, duplicates


def _seqlens_from_meta(meta: dict):
    seqlens = meta.get("seqlens")
    if seqlens:
        return [int(item[0]) if isinstance(item, (list, tuple)) else int(item) for item in seqlens]
    cu = meta.get("cu_seqlens") or meta.get("cu_seqs")
    if cu:
        values = [int(item) for item in cu]
        return [b - a for a, b in zip(values, values[1:])]
    return None


def load_ranks(root: str | Path, exclude_dir: str | Path | None = None):
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"dump directory not found: {root}")
    exclude = Path(exclude_dir) if exclude_dir is not None else None
    rank_dirs = sorted(root.glob("rank_*"), key=_rank_number)
    if not rank_dirs:
        meta = _load_meta(root, exclude)
        tensors, duplicates = _load_tensors(root, exclude)
        return [
            {
                "rank": 0,
                "cp_rank": int(meta.get("cp_rank", 0)),
                "meta": meta,
                "tensors": tensors,
                "duplicates": duplicates,
            }
        ]

    ranks = []
    for rank_dir in rank_dirs:
        meta = _load_meta(rank_dir, exclude)
        tensors, duplicates = _load_tensors(rank_dir, exclude)
        ranks.append(
            {
                "rank": int(meta.get("rank", _rank_number(rank_dir))),
                "cp_rank": int(meta.get("cp_rank", meta.get("rank", _rank_number(rank_dir)))),
                "meta": meta,
                "tensors": tensors,
                "duplicates": duplicates,
            }
        )
    ranks.sort(key=lambda item: item["cp_rank"])
    return ranks


def _split_by_lengths(tensor, lengths):
    if any(length <= 0 for length in lengths):
        raise ValueError(f"invalid sequence lengths: {lengths}")
    total = sum(lengths)
    if int(tensor.shape[0]) != total:
        raise ValueError(
            f"tensor first dim {tensor.shape[0]} != sum(seqlens) {total}; "
            "check seqlens and whether the tensor is already packed"
        )
    chunks = []
    offset = 0
    for length in lengths:
        chunks.append(tensor[offset : offset + length])
        offset += length
    return chunks


def _split_cp_rank(tensor, seqlens, cp_size):
    if any(length % cp_size for length in seqlens):
        raise ValueError(f"every sequence length must be divisible by cp_size={cp_size}: {seqlens}")
    return _split_by_lengths(tensor, [length // cp_size for length in seqlens])


def reorder_cp(rank_tensors, seqlens, cp_size: int, layout: str = "zigzag"):
    """Restore one logical tensor from per-CP-rank shards."""
    if cp_size < 1:
        raise ValueError("cp_size must be >= 1")
    if len(rank_tensors) != cp_size:
        raise ValueError(f"expected {cp_size} CP shards, got {len(rank_tensors)}")
    if cp_size == 1:
        return rank_tensors[0]

    torch = _torch()
    pieces = [_split_cp_rank(tensor, seqlens, cp_size) for tensor in rank_tensors]
    sequences = []
    for seq_index, length in enumerate(seqlens):
        if layout == "contiguous":
            sequences.append(torch.cat([pieces[r][seq_index] for r in range(cp_size)], dim=0))
            continue
        if length % (2 * cp_size):
            raise ValueError(f"zigzag requires each sequence length divisible by 2*cp_size={2 * cp_size}: {length}")
        chunk = length // (2 * cp_size)
        firsts = []
        seconds = []
        for rank in range(cp_size):
            segment = pieces[rank][seq_index]
            firsts.append(segment[:chunk])
            seconds.append(segment[chunk:])
        sequences.append(torch.cat(firsts + list(reversed(seconds)), dim=0))
    return torch.cat(sequences, dim=0)


def normalize_cp(ranks, seqlens, cp_size: int, layout: str):
    common = set(ranks[0]["tensors"])
    for rank in ranks[1:]:
        common &= set(rank["tensors"])
    normalized = {}
    missing = {}
    for key in sorted(common):
        try:
            normalized[key] = reorder_cp(
                [rank["tensors"][key] for rank in ranks],
                seqlens,
                cp_size,
                layout,
            )
        except Exception as exc:
            missing[key] = str(exc)
    return normalized, missing


def _pack_kind(key: str) -> str:
    lower = key.lower()
    if "position" in lower and ("id" in lower or lower.endswith("position") or lower.endswith("positions")):
        return "position"
    if ("attention" in lower or "attn" in lower) and "mask" in lower:
        return "attention_mask"
    if "mask" in lower:
        return "mask"
    return "tensor"


def _pack_segments(key: str, tensor, seqlens):
    """Split one packed tensor and restore recognized pack-aware semantics."""
    torch = _torch()
    total = sum(seqlens)
    if int(tensor.shape[0]) != total:
        raise ValueError(
            f"tensor first dim {tensor.shape[0]} != sum(seqlens) {total}; "
            "check seqlens and whether the tensor is already packed"
        )
    kind = _pack_kind(key)
    if kind == "position":
        chunks = []
        for length in seqlens:
            positions = torch.arange(length, dtype=tensor.dtype, device=tensor.device)
            if tensor.ndim > 1:
                positions = positions.view(-1, *([1] * (tensor.ndim - 1))).expand(tensor.shape).clone()
            chunks.append(positions)
        return chunks, "position_reset"
    if kind == "attention_mask":
        if tensor.ndim != 2 or int(tensor.shape[1]) != total:
            raise ValueError(
                f"attention mask {key} has shape {list(tensor.shape)}; "
                f"expected [{total}, {total}] for block-diagonal rebuild"
            )
        blocks = [torch.ones((length, length), dtype=tensor.dtype, device=tensor.device) for length in seqlens]
        return blocks, "attention_mask_block_diag"
    # Generic token-major tensors (and 1D/row masks) only need dim-0 slicing.
    return _split_by_lengths(tensor, seqlens), "split"


def normalize_pack(ranks, seqlens):
    """Split the first rank's packed tensors into per-sequence segments."""
    tensors = ranks[0]["tensors"]
    segments = {}
    errors = {}
    transforms = {}
    for key, tensor in sorted(tensors.items()):
        try:
            chunks, transform = _pack_segments(key, tensor, seqlens)
        except Exception as exc:
            errors[key] = str(exc)
            continue
        segments[key] = chunks
        transforms[key] = transform
    return segments, errors, transforms


def _safe_name(key: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "__", key)


def _torch_save(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch = _torch()
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as handle:
        torch.save(payload, handle)
        handle.flush()
        import os

        os.fsync(handle.fileno())
    tmp.replace(path)


def _compare_with(normalized: dict, other_root: str | Path) -> dict:
    other_root = Path(other_root)
    other_path = other_root / "dump.pt" if other_root.is_dir() else other_root
    other = _load_file(other_path)
    torch = _torch()
    items = []
    for key in sorted(set(normalized) | set(other)):
        if key not in normalized or key not in other:
            items.append({"key": key, "status": "MISSING_SIDE"})
            continue
        left = normalized[key]
        right = other[key]
        if list(left.shape) != list(right.shape):
            items.append({"key": key, "status": "SHAPE_DIFF", "train": list(left.shape), "infer": list(right.shape)})
            continue
        bitwise = bool(torch.equal(left, right))
        a = left.detach().double().reshape(-1)
        b = right.detach().double().reshape(-1)
        denom = float(a.norm().item()) * float(b.norm().item())
        cosine = 1.0 if denom == 0 and bitwise else (float(torch.dot(a, b).item()) / denom if denom else 0.0)
        max_abs = float((a - b).abs().max().item()) if a.numel() else 0.0
        items.append(
            {
                "key": key,
                "status": "EXACT" if bitwise else "DIFF",
                "cosine": cosine,
                "max_abs": max_abs,
            }
        )
    failed = [item for item in items if item["status"] in {"DIFF", "SHAPE_DIFF"}]
    missing = [item for item in items if item["status"] == "MISSING_SIDE"]
    status = "fail" if failed else ("partial" if missing else "pass")
    return {"status": status, "items": items, "mismatch": len(failed), "missing": len(missing)}


def normalize(
    dump_dir: str | Path,
    out_dir: str | Path,
    mode: str = "auto",
    layout: str | None = None,
    seqlens=None,
    cp_size: int | None = None,
    compare_with: str | Path | None = None,
) -> dict:
    dump_root = Path(dump_dir)
    out_dir = Path(out_dir)
    dump_resolved = dump_root.resolve()
    out_resolved = out_dir.resolve()
    if out_resolved == dump_resolved or dump_resolved.is_relative_to(out_resolved):
        raise ValueError("--out must not be --dump-dir or an ancestor of it")
    for rank_dir in sorted(dump_root.glob("rank_*")):
        rank_resolved = rank_dir.resolve()
        if rank_resolved == out_resolved or rank_resolved.is_relative_to(out_resolved):
            raise ValueError(f"--out must not contain input rank directory: {rank_dir}")

    ranks = load_ranks(dump_dir, exclude_dir=out_resolved)
    if not ranks:
        raise ValueError("no rank data found")
    meta = ranks[0]["meta"]
    if cp_size is None:
        cp_size = int(meta.get("cp_size", meta.get("context_parallel_size", 1)))
    if layout is None:
        layout = str(meta.get("layout", "zigzag")).lower()
    if seqlens is None:
        seqlens = _seqlens_from_meta(meta)
    if mode == "auto":
        mode = str(meta.get("mode", "cp" if cp_size > 1 else "pack")).lower()
    if mode == "cp" and not seqlens:
        raise ValueError("CP normalization requires seqlens (meta.seqlens or --seqlens)")
    if mode == "pack" and not seqlens:
        raise ValueError("pack normalization requires seqlens (meta.seqlens or --seqlens)")
    if mode == "pack" and len(ranks) > 1:
        raise ValueError("pack mode expects one packed rank; use one rank directory at a time")

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": "parallel-layout-normalize/v1",
        "dump_dir": str(dump_dir),
        "out_dir": str(out_dir),
        "mode": mode,
        "layout": layout,
        "cp_size": cp_size,
        "seqlens": list(seqlens or []),
        "source_ranks": [rank["rank"] for rank in ranks],
        "duplicate_keys": {str(rank["rank"]): sorted(set(rank["duplicates"])) for rank in ranks},
    }

    normalized = {}
    segments = {}
    errors = {}
    if mode == "cp":
        normalized, errors = normalize_cp(ranks, seqlens, cp_size, layout)
        _torch_save(out_dir / "dump.pt", normalized)
        manifest["keys"] = sorted(normalized)
    elif mode == "pack":
        segments, errors, transforms = normalize_pack(ranks, seqlens)
        _torch_save(out_dir / "dump.pt", ranks[0]["tensors"])
        for key, chunks in segments.items():
            for index, chunk in enumerate(chunks):
                _torch_save(out_dir / "segments" / _safe_name(key) / f"seq_{index:04d}.pt", chunk)
        manifest["segments"] = {key: [list(chunk.shape) for chunk in chunks] for key, chunks in segments.items()}
        manifest["transforms"] = transforms
        manifest["keys"] = sorted(segments)
    else:
        raise ValueError(f"unsupported mode: {mode}")

    manifest["errors"] = errors
    manifest["status"] = "normalized" if not errors else "partial"
    if compare_with:
        manifest["comparison"] = _compare_with(normalized if mode == "cp" else ranks[0]["tensors"], compare_with)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump-dir", required=True, help="dump root containing rank_*/meta.json and tensors")
    parser.add_argument("--out", default=None, help="normalized output directory (default: <dump>/normalized)")
    parser.add_argument("--mode", choices=("auto", "cp", "pack"), default="auto")
    parser.add_argument("--layout", choices=("zigzag", "contiguous"), default=None)
    parser.add_argument("--seqlens", help="comma-separated sequence lengths; overrides meta")
    parser.add_argument("--cu-seqlens", help="comma-separated cumulative sequence lengths; overrides meta")
    parser.add_argument("--cp-size", type=int, default=None)
    parser.add_argument("--compare-with", help="another normalized dump.pt to compare after normalization")
    args = parser.parse_args(argv)

    seqlens = None
    if args.seqlens:
        seqlens = [int(item) for item in args.seqlens.split(",") if item.strip()]
    elif args.cu_seqlens:
        values = [int(item) for item in args.cu_seqlens.split(",") if item.strip()]
        seqlens = [b - a for a, b in zip(values, values[1:])]

    out = args.out or str(Path(args.dump_dir) / "normalized")
    try:
        manifest = normalize(
            args.dump_dir,
            out,
            mode=args.mode,
            layout=args.layout,
            seqlens=seqlens,
            cp_size=args.cp_size,
            compare_with=args.compare_with,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(f"normalized: {out}")
    print(f"mode: {manifest['mode']}, layout: {manifest['layout']}, keys: {len(manifest['keys'])}")
    if manifest["errors"]:
        print(f"errors: {len(manifest['errors'])}")
        return 2
    comparison = manifest.get("comparison")
    if comparison and comparison["status"] == "fail":
        return 1
    if comparison and comparison["status"] == "partial":
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
