#!/usr/bin/env python3
"""从标准分片 checkpoint 生成只保留前 N 层的减层模型目录（加速 logits 采集迭代）。

保留 `model.embed_tokens` / `model.layers.0..N-1` / `model.norm` / `lm_head`，
改写 `num_hidden_layers=N`、`num_nextn_predict_layers=0`（丢弃 MTP），
分词器与生成配置原样复制。

只接受带 `model.safetensors.index.json` 的标准 HF 分片 checkpoint。
容器里模型挂载目录通常只读，`--out` 写到可写目录。
"""

import argparse
import json
import shutil
from pathlib import Path

from safetensors.torch import safe_open, save_file

ALWAYS = ("model.embed_tokens.", "model.norm.", "lm_head.")
EXTRA_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "generation_config.json",
    "configuration.json",
    "vocab.json",
    "merges.txt",
    "processor_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
)


def keep(name: str, layers: set[int]) -> bool:
    if name.startswith(ALWAYS):
        return True
    if name.startswith("model.layers."):
        try:
            return int(name.split(".")[2]) in layers
        except (IndexError, ValueError):
            return False
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--layers", type=int, default=5)
    parser.add_argument("--force", action="store_true", help="目标目录已存在时删除重建")
    args = parser.parse_args()

    src = Path(args.model_path)
    dst = Path(args.out)
    if args.layers < 1:
        raise SystemExit("--layers must be >= 1")
    index_path = src / "model.safetensors.index.json"
    if not index_path.is_file():
        raise SystemExit(f"not a sharded checkpoint: {index_path} missing")

    index = json.loads(index_path.read_text())
    weight_map = index["weight_map"]
    layers = set(range(args.layers))
    targets = [name for name in weight_map if keep(name, layers)]
    if not targets:
        raise SystemExit(f"no tensors kept under {src}")

    by_shard: dict[str, list[str]] = {}
    for name in targets:
        by_shard.setdefault(weight_map[name], []).append(name)

    if dst.exists():
        if not args.force:
            raise SystemExit(f"{dst} already exists; pass --force to replace it")
        shutil.rmtree(dst)
    dst.mkdir(parents=True)

    new_map: dict[str, str] = {}
    total_size = 0
    count = len(by_shard)
    for i, (shard, names) in enumerate(sorted(by_shard.items()), start=1):
        tensors = {}
        with safe_open(src / shard, framework="pt", device="cpu") as handle:
            for name in names:
                tensors[name] = handle.get_tensor(name)
        out_name = f"model-{i:05d}-of-{count:05d}.safetensors"
        save_file(tensors, dst / out_name, metadata={"format": "pt"})
        for name in names:
            new_map[name] = out_name
            total_size += tensors[name].numel() * tensors[name].element_size()
        print(f"[{i}/{count}] {shard} -> {out_name} ({len(names)} tensors)", flush=True)
        del tensors

    (dst / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": new_map}, indent=2)
    )

    config = json.loads((src / "config.json").read_text())
    config["num_hidden_layers"] = args.layers
    if "num_nextn_predict_layers" in config:
        config["num_nextn_predict_layers"] = 0
    (dst / "config.json").write_text(json.dumps(config, indent=2))

    for name in EXTRA_FILES:
        source = src / name
        if source.is_file():
            shutil.copy2(source, dst / name)

    print(
        json.dumps(
            {
                "out": str(dst),
                "layers": args.layers,
                "kept_tensors": len(new_map),
                "shards": count,
                "size_gib": round(total_size / 2**30, 2),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
