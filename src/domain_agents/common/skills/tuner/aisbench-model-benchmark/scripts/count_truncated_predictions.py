#!/usr/bin/env python3
"""统计 AISBench 精度预测中被 ``max_out_len`` 截断的样本数（与模型无关）。

AISBench 的 predictions JSONL 不记录输出 token 数或结束原因，因此用被测服务的
tokenizer 重新计数每条 ``prediction``：token 数达到 ``max_out_len - slack`` 即视为截断
（``slack`` 吸收重新分词与服务端分词的细小差异，缺省 4）。思考型模型在过小的
``max_out_len`` 下会大面积截断在推理中途，此时准确率退化为从半截输出抽取的选项，
不能作为整网精度门禁的读数。

用法：
  python count_truncated_predictions.py \\
      --predictions <AISBench 输出>/predictions/service/gpqa_diamond_0_shot_str.jsonl \\
      --tokenizer <被测模型路径> --max-out-len 3072 --output truncation.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DEFAULT_SLACK = 4


def load_predictions(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except ValueError:
        # 只按 "\n" 切：str.splitlines() 还会在  /\x85 等 Unicode 行分隔符处切，
        # 模型输出常含这类字符（JSON 不转义它们），会把一条记录切断。
        data = [json.loads(line) for line in text.split("\n") if line.strip()]
    rows = list(data.values()) if isinstance(data, dict) else data
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path}: 没有预测记录")
    predictions = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not isinstance(row.get("prediction"), str):
            raise ValueError(f"{path}: 第 {index} 条缺少字符串 prediction")
        predictions.append(row["prediction"])
    return predictions


def count_truncated(predictions, encode, max_out_len: int, slack: int = DEFAULT_SLACK) -> dict:
    if type(max_out_len) is not int or max_out_len < 1:
        raise ValueError("max_out_len 必须是正整数")
    if type(slack) is not int or not 0 <= slack < max_out_len:
        raise ValueError("slack 必须是 [0, max_out_len) 内的整数")
    threshold = max_out_len - slack
    lengths = [len(encode(text)) for text in predictions]
    truncated = sum(length >= threshold for length in lengths)
    return {"num_samples": len(lengths), "truncated_samples": truncated,
            "truncated_pct": truncated / len(lengths) * 100 if lengths else 0.0,
            "max_out_len": max_out_len, "threshold_tokens": threshold, "slack": slack,
            "max_tokens_observed": max(lengths) if lengths else 0,
            "method": "retokenized prediction length >= max_out_len - slack"}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--tokenizer", required=True, help="被测服务的模型/tokenizer 路径")
    parser.add_argument("--max-out-len", type=int, required=True)
    parser.add_argument("--slack", type=int, default=DEFAULT_SLACK)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        from transformers import AutoTokenizer
    except ImportError:
        print("[ERROR] 需要 transformers（用 AISBench tester 的解释器运行）", file=sys.stderr)
        return 2
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    try:
        result = count_truncated(load_predictions(args.predictions),
                                 lambda text: tokenizer.encode(text, add_special_tokens=False),
                                 args.max_out_len, args.slack)
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2
    result.update(predictions=str(args.predictions), tokenizer=str(args.tokenizer))
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
