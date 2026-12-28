#!/usr/bin/env python3
"""Append one round to history/history.yaml + history/accuracy.yaml.

由评测后的执行者调用：eval_result.json 已就绪、交观测之前。
Writes JSON (valid YAML 1.2) so it works without PyYAML.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(work: Path, path: str | None) -> str | None:
    if not path:
        return None
    p = Path(path)
    if not p.is_absolute():
        p = work / p
    try:
        return str(p.resolve().relative_to(work))
    except ValueError:
        return str(p.resolve())


def load(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception:  # noqa: BLE001
        try:
            import yaml  # type: ignore
            return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except Exception:
            return {}


def dump(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--round", required=True, type=int)
    ap.add_argument("--quant-config", required=True)
    ap.add_argument("--quantized", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--eval-result", required=True)
    ap.add_argument("--fp-baseline", default="")
    args = ap.parse_args()

    work = Path(args.workdir).resolve()
    history_path = work / "history" / "history.yaml"
    accuracy_path = work / "history" / "accuracy.yaml"
    eval_path = Path(args.eval_result)
    if not eval_path.is_absolute():
        eval_path = work / eval_path
    eval_data = json.loads(eval_path.read_text(encoding="utf-8-sig"))
    datasets = eval_data.get("datasets") or {}

    quant_config_path = Path(args.quant_config)
    if not quant_config_path.is_absolute():
        quant_config_path = work / quant_config_path

    record = {
        "round": args.round,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "quant_config": rel(work, args.quant_config),
        "quant_config_sha256": sha(quant_config_path) if quant_config_path.is_file() else None,
        "quantized": rel(work, args.quantized),
        "quant_log": rel(work, args.log),
        "eval_result": rel(work, args.eval_result),
    }
    history = load(history_path)
    rounds = [r for r in history.get("rounds", []) if r.get("round") != args.round]
    rounds.append(record)
    history["rounds"] = sorted(rounds, key=lambda r: r.get("round", 0))
    dump(history_path, history)

    acc = load(accuracy_path)
    ds_map = acc.setdefault("datasets", {})
    for name, item in datasets.items():
        rows = [r for r in ds_map.get(name, []) if r.get("round") != args.round]
        rows.append({
            "round": args.round,
            "score": item.get("score"),
            "evidence": (item.get("evidence") or {}).get("path"),
        })
        ds_map[name] = sorted(rows, key=lambda r: r.get("round", 0))
    dump(accuracy_path, acc)
    print(json.dumps({"status": "ok", "history": str(history_path), "accuracy": str(accuracy_path)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

