#!/usr/bin/env python3
"""count_truncated_predictions.py：GPQA 精度读数的截断统计（与模型无关）。

真机来历：Qwen3-0.6B 在 AISBench 模板缺省 max_out_len=512 下跑 GPQA-Diamond 全量，
198 条中 194 条重新分词后落在 511~521 token（撞上上限、截断在思考中途），
准确率 23.74% 低于四选一随机水平——这样的读数不能作整网精度门禁的锚。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parents[4]
        / "src"
        / "domain_agents"
        / "common"
        / "skills"
        / "tuner"
        / "aisbench-model-benchmark"
        / "scripts"
    ),
)

from count_truncated_predictions import count_truncated, load_predictions, main  # noqa: E402


def encode_words(text):
    return text.split()


def test_threshold_uses_slack_for_retokenization_drift():
    # max_out_len=10、slack=4 → 阈值 6：长度 6 与 12 判截断，5 不判。
    predictions = ["w " * 5, "w " * 6, "w " * 12, "w"]
    result = count_truncated(predictions, encode_words, 10)
    assert result["truncated_samples"] == 2
    assert result["threshold_tokens"] == 6
    assert result["num_samples"] == 4
    assert result["truncated_pct"] == 50.0
    assert result["max_tokens_observed"] == 12
    # 双向对照：slack=0 时阈值就是上限本身，长度 6 不再算截断。
    assert count_truncated(predictions, encode_words, 10, slack=0)["truncated_samples"] == 1


@pytest.mark.parametrize("max_out_len,slack", [(0, 0), (10, -1), (10, 10), (True, 0), (10.0, 0)])
def test_invalid_limits_are_rejected(max_out_len, slack):
    with pytest.raises(ValueError):
        count_truncated(["a"], encode_words, max_out_len, slack)


def test_loads_aisbench_jsonl_and_rejects_rows_without_prediction(tmp_path):
    rows = [{"id": "0", "prediction": "<think>\nhalf", "gold": "D"},
            {"id": "1", "prediction": "done </think> A", "gold": "A"}]
    path = tmp_path / "gpqa_diamond_0_shot_str.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    assert load_predictions(path) == ["<think>\nhalf", "done </think> A"]
    path.write_text(json.dumps({"0": rows[0]}), encoding="utf-8")
    assert load_predictions(path) == ["<think>\nhalf"]
    path.write_text(json.dumps({"id": "0", "gold": "D"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_predictions(path)
    path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        load_predictions(path)


def test_unicode_line_separators_inside_predictions_do_not_split_records(tmp_path):
    # 真机回归：GPQA 输出含   / \x85（JSON 原样保留不转义），splitlines() 会把记录切断。
    rows = [{"prediction": "a b\x85c", "gold": "A"}, {"prediction": "d", "gold": "B"}]
    path = tmp_path / "p.jsonl"
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    assert load_predictions(path) == ["a b\x85c", "d"]


def test_cli_reports_missing_transformers_instead_of_guessing(tmp_path, monkeypatch, capsys):
    path = tmp_path / "p.jsonl"
    path.write_text(json.dumps({"prediction": "x"}) + "\n", encoding="utf-8")
    monkeypatch.setitem(sys.modules, "transformers", None)
    code = main(["--predictions", str(path), "--tokenizer", str(tmp_path), "--max-out-len", "8"])
    assert code == 2
    assert "transformers" in capsys.readouterr().err
