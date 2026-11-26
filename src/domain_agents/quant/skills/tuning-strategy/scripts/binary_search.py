#!/usr/bin/env python3
"""二分回退决策（按整层回退，绝对百分点口径）。

候选数 N 由调用方按模型给出：通常是 `num_hidden_layers`（整层 `model.layers.{i}.*`），
是否把 `lm_head` 算作一个候选由调用方决定；**不假定任何固定层数**。

k = 回退的候选数；k=0 是全量化，k=N 是全部回退（≈浮点模型）。

规则：
  1. 首轮 k=0；
  2. k=0 不达标后，先测上界 k=N：
     - N 仍不达标 => no_solution；
     - N 达标 => 在 (0,N) 上二分；
  3. 每轮取 (lo+hi)//2，lo=最大不达标 k，hi=最小达标 k；
  4. hi-lo<=1 时边界 = hi。
"""
from __future__ import annotations

import argparse
import json


def decide(rows: list[dict], fp_score: float, target_loss: float, candidates: int,
           labels: list[str] | None = None) -> dict:
    """rows: [{"k": int, "score": float}, ...]（轮次顺序）。"""
    if candidates <= 0:
        raise ValueError("candidates 必须是正整数")
    full = candidates
    labels = labels or [f"candidate_{i}" for i in range(candidates)]
    if len(labels) != candidates:
        raise ValueError(f"labels 数量 {len(labels)} != candidates {candidates}")

    lo, hi = -1, None
    tested = {}
    for row in rows:
        k, score = int(row["k"]), float(row["score"])
        tested[k] = score
        if fp_score - score < target_loss:
            hi = k if hi is None else min(hi, k)
        else:
            lo = max(lo, k)

    if not rows:
        k, final, status = 0, False, "start"
    elif hi is None:
        if full not in tested:
            k, final, status = full, False, "upper_bound"
        else:
            k, final, status = full, True, "no_solution"
    elif hi - lo <= 1:
        k, final, status = hi, True, "boundary"
    else:
        k, final, status = (lo + hi) // 2, False, "binary"

    return {
        "k": k,
        "lo": lo,
        "hi": hi if hi is not None else full,
        "final": final,
        "status": status,
        "exclude": labels[:k],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True, help="JSON: [{\"k\":0,\"score\":54.0}, ...]")
    ap.add_argument("--candidates", type=int, required=True,
                    help="该模型的整层候选数（如 num_hidden_layers，或加 lm_head 后的总数）")
    ap.add_argument("--labels", help="可选 JSON 数组，候选标签顺序；默认 candidate_i")
    ap.add_argument("fp_score", type=float)
    ap.add_argument("target_loss", type=float)
    a = ap.parse_args()
    labels = json.loads(a.labels) if a.labels else None
    print(json.dumps(decide(json.loads(a.rows), a.fp_score, a.target_loss, a.candidates, labels),
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
