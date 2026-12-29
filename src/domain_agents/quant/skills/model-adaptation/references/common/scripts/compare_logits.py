#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""Compare before/after final logits on the predicted position.

Both files are written by the adapter's capture tail (``logits-*.safetensors``).
Only the last position is compared: it is the distribution the model uses for
its next token, which is what the Smooth transform must preserve.

Passing requires both checks:

    relative_mse = ||after - before||^2 / ||before||^2 <= 1e-2
    cosine       = <after, before> / (||after|| ||before||) >= 0.99
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = "msagent.final_logits_comparison/v1"
DEFAULT_MIN_COSINE = 0.99
DEFAULT_MAX_RELATIVE_MSE = 1e-2


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_last(path: Path, label: str) -> np.ndarray:
    from safetensors.numpy import load_file

    payload = load_file(str(path))
    if "logits" not in payload:
        raise ValueError(f"{path} has no 'logits' tensor, keys: {sorted(payload)}")
    logits = np.asarray(payload["logits"], dtype=np.float64)
    if logits.ndim < 2:
        raise ValueError(
            f"{label} logits must keep a position and a vocabulary dimension, got {logits.shape}"
        )
    if int(np.prod(logits.shape[:-1])) != 1:
        raise ValueError(
            f"{label} logits must hold exactly one position, got shape {tuple(logits.shape)}; "
            "slice [:, -1, :] in the capture tail"
        )
    if not np.isfinite(logits).all():
        raise ValueError(f"{label} logits contain NaN or Inf")
    return logits.reshape(-1, logits.shape[-1])[0]


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator == 0.0:
        raise ValueError("cannot compute cosine: one of the vectors is all zeros")
    return float(np.dot(left, right) / denominator)


def compare(
    before_path: Path,
    after_path: Path,
    *,
    algorithm: str,
    min_cosine: float = DEFAULT_MIN_COSINE,
    max_relative_mse: float = DEFAULT_MAX_RELATIVE_MSE,
    threshold_reason: str | None = None,
) -> dict[str, Any]:
    before = _load_last(before_path, "before")
    after = _load_last(after_path, "after")
    if before.shape != after.shape:
        raise ValueError(f"vocabulary mismatch: before {before.shape} vs after {after.shape}")

    difference = after - before
    mse = float(np.mean(difference**2))
    baseline_power = float(np.mean(before**2))
    relative_mse = mse / baseline_power if baseline_power else float("inf")
    cosine = _cosine(after, before)
    absolute = np.abs(difference)

    checks = {
        "relative_mse_passed": relative_mse <= max_relative_mse,
        "cosine_passed": cosine >= min_cosine,
    }
    return {
        "schema": SCHEMA,
        "algorithm": algorithm,
        "passed": all(checks.values()),
        "checks": checks,
        "compared_scope": "last_position",
        "vocabulary_size": int(before.shape[-1]),
        "before": {"path": str(before_path), "sha256": _sha256(before_path)},
        "after": {"path": str(after_path), "sha256": _sha256(after_path)},
        "metrics": {
            "mse": mse,
            "relative_mse": relative_mse,
            "cosine_similarity": cosine,
            "max_abs_error": float(absolute.max()),
            "mean_abs_error": float(absolute.mean()),
        },
        "thresholds": {
            "max_relative_mse": max_relative_mse,
            "min_cosine_similarity": min_cosine,
            "reason": threshold_reason,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", required=True)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-cosine", type=float, default=DEFAULT_MIN_COSINE)
    parser.add_argument("--max-relative-mse", type=float, default=DEFAULT_MAX_RELATIVE_MSE)
    parser.add_argument("--threshold-reason", default=None)
    args = parser.parse_args()

    result = compare(
        args.before.expanduser().resolve(),
        args.after.expanduser().resolve(),
        algorithm=args.algorithm,
        min_cosine=args.min_cosine,
        max_relative_mse=args.max_relative_mse,
        threshold_reason=args.threshold_reason,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"passed": result["passed"], "metrics": result["metrics"]}, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
