#!/usr/bin/env python3
"""compare_aisbench_predictions.py 单元测试（115修 B/C/D）。

三缺陷的钉子：单配对模式不落 passed（执行器折叠成 False，一轮字面全对也被
记成精度回归）、mismatch_count 无产出方（执行器读该键恒 null）、--optimized
单值（执行器循环传多份只留最后一个）。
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

from compare_aisbench_predictions import main  # noqa: E402


def _preds(path: Path, texts: list[str]) -> Path:
    """落一份 predictions 文件（列表形态、prediction 键、id 序）。"""
    path.write_text(
        json.dumps(
            [{"id": i, "prediction": t} for i, t in enumerate(texts)],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return path


def _run_compare(monkeypatch, tmp_path: Path, *argv: str) -> dict:
    """跑脚本主入口（argparse 读 sys.argv），出 golden_compare.json 内容。"""
    out = tmp_path / "golden_compare.json"
    monkeypatch.setattr(sys, "argv", ["compare_aisbench_predictions.py", *argv,
                                      "--output", str(out)])
    assert main() == 0
    return json.loads(out.read_text(encoding="utf-8"))


@pytest.fixture
def golden_dir(tmp_path: Path) -> Path:
    d = tmp_path / "golden"
    d.mkdir()
    return d


def test_single_pair_literal_match_passes(golden_dir, tmp_path, monkeypatch):
    """115 停泊案的钉子：单配对字面全对 → passed=True。

    修前单配对不写 passed，执行器把缺席折叠成 False——DECIDE 据此误杀。"""
    base = _preds(golden_dir / "base.json", ["a", "b", "c"])
    opt = _preds(golden_dir / "opt.json", ["a", "b", "c"])
    report = _run_compare(
        monkeypatch,
        tmp_path, "--baseline", str(base), "--optimized", str(opt)
    )
    assert report["passed"] is True
    assert report["match_rate"] == 100.0
    assert report["mismatch_count"] == 0
    assert report["mismatch_examples"] == []


def test_single_pair_below_threshold_fails_with_remedy(golden_dir, tmp_path, monkeypatch):
    """单配对 <99% → passed=False，note 带加采样修法（不是底座法的措辞）。"""
    base = _preds(golden_dir / "base.json", ["a", "b", "c"])
    opt = _preds(golden_dir / "opt.json", ["a", "x", "c"])
    report = _run_compare(
        monkeypatch,
        tmp_path, "--baseline", str(base), "--optimized", str(opt)
    )
    assert report["passed"] is False
    assert report["match_rate"] == 66.67
    assert report["mismatch_count"] == 1
    assert "加采样" in report["note"]


def test_single_pair_gray_band_writes_no_verdict(golden_dir, tmp_path, monkeypatch):
    """单配对 [99,100) → 判不了：不落 passed、note 说明加采样（灰带交判定侧
    按缺省处理——执行器保守侧 False）。"""
    base = _preds(golden_dir / "base.json", [f"t{i}" for i in range(100)])
    opt = _preds(golden_dir / "opt.json", [f"t{i}" for i in range(100)])
    texts = json.loads(opt.read_text(encoding="utf-8"))
    texts[0]["prediction"] = "changed"
    opt.write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
    report = _run_compare(
        monkeypatch,
        tmp_path, "--baseline", str(base), "--optimized", str(opt)
    )
    assert report["match_rate"] == 99.0
    assert "passed" not in report
    assert "加采样" in report["note"]


def test_baseline_floor_method_passes_and_fails(golden_dir, tmp_path, monkeypatch):
    """底座法：中位数 ≥ 底座下沿 pass；低于落 passed=False 且 note 用底座法
    措辞（不得单次判否）。"""
    b1 = _preds(golden_dir / "b1.json", ["a", "b", "c"])
    b2 = _preds(golden_dir / "b2.json", ["a", "b", "c"])
    b3 = _preds(golden_dir / "b3.json", ["a", "b", "c"])
    ok_opt = _preds(golden_dir / "ok.json", ["a", "b", "c"])
    report = _run_compare(
        monkeypatch,
        tmp_path,
        "--baseline", str(b1), "--baseline", str(b2), "--baseline", str(b3),
        "--optimized", str(ok_opt),
    )
    assert report["passed"] is True
    assert report["baseline_floor"] == 100.0

    bad_opt = _preds(golden_dir / "bad.json", ["a", "x", "c"])
    report = _run_compare(
        monkeypatch,
        tmp_path,
        "--baseline", str(b1), "--baseline", str(b2), "--baseline", str(b3),
        "--optimized", str(bad_opt),
    )
    assert report["passed"] is False
    assert "不得据此单次判否" in report["note"]


def test_baseline_only_drops_floor_and_worst_count(golden_dir, tmp_path, monkeypatch):
    """仅建底座：无 passed，mismatch_count＝底座互比最差配对的真值计数
    （修前该模式一个计数都不落）。"""
    b1 = _preds(golden_dir / "b1.json", ["a", "b", "c"])
    b2 = _preds(golden_dir / "b2.json", ["a", "x", "c"])
    report = _run_compare(
        monkeypatch,
        tmp_path, "--baseline", str(b1), "--baseline", str(b2)
    )
    assert "passed" not in report
    assert report["mismatch_count"] == 1
    assert report["baseline_pairwise"][0]["mismatch_count"] == 1
    assert "仅建底座" in report["note"]


def test_multiple_optimized_samples_cross_product(golden_dir, tmp_path, monkeypatch):
    """--optimized 可重复（修前单值，执行器循环传多份只留最后一份）：每份
    optimized 对每个 baseline 各比一次，聚合＝配对全集中位数，mismatch_count
    取最差配对。"""
    base = _preds(golden_dir / "base.json", ["a", "b", "c", "d", "e"])
    opt1 = _preds(golden_dir / "opt1.json", ["a", "b", "c", "d", "e"])
    opt2 = _preds(golden_dir / "opt2.json", ["a", "b", "c", "d", "x"])
    report = _run_compare(
        monkeypatch,
        tmp_path,
        "--baseline", str(base),
        "--optimized", str(opt1), "--optimized", str(opt2),
    )
    pairs = {entry["pair"] for entry in report["optimized_vs_baseline"]}
    assert pairs == {
        "optimized_r1_vs_baseline_r1",
        "optimized_r2_vs_baseline_r1",
    }
    # 中位数(100, 80)=90 → 单配对阈值判 False
    assert report["match_rate"] == 90.0
    assert report["passed"] is False
    # 最差配对的真值计数，不再是截断示例
    assert report["mismatch_count"] == 1
    assert report["mismatch_examples"][0]["other"] == "x"


def test_missing_requests_count_as_mismatch(golden_dir, tmp_path, monkeypatch):
    """长度不等按长侧计，缺额计不一致——mismatch_count 如实数缺件。"""
    base = _preds(golden_dir / "base.json", ["a", "b", "c"])
    opt = _preds(golden_dir / "opt.json", ["a", "b"])
    report = _run_compare(
        monkeypatch,
        tmp_path, "--baseline", str(base), "--optimized", str(opt)
    )
    assert report["mismatch_count"] == 1
    assert report["mismatch_examples"][0]["other"] == "<missing>"


def test_empty_baseline_prediction_no_shift_cascade(golden_dir, tmp_path, monkeypatch):
    """钉（配对错位，1.95 27B round-6 现场复刻）：baseline 帧空串是真实生成
    结果，**保位参与比对**而非丢弃——修前 from_record 把空串当不可提取静默
    丢掉，baseline 列左移一条，帧 8 起整段错位比对＋末帧 <missing>，一个
    数据问题放大成 8 帧假 mismatch（账面一致率 37.5%，逐位真值 93.75%）。
    现场值复刻：帧 8 baseline 空串、optimized 为真机文本，其余 15 帧一致。
    """
    frames = [f"t{i}" for i in range(16)]
    base_texts = list(frames)
    base_texts[8] = ""  # 现场实值：baseline 对该 prompt 零产出
    base = _preds(golden_dir / "base.json", base_texts)
    opt_texts = list(frames)
    opt_texts[8] = "\n```python\nsum(nums)\n```"  # round-6 真机文本
    opt = _preds(golden_dir / "opt.json", opt_texts)
    report = _run_compare(
        monkeypatch,
        tmp_path, "--baseline", str(base), "--optimized", str(opt)
    )
    # 只有帧 8 一条真生成差（空串对非空）——不再有错位级联与 <missing>
    assert report["mismatch_count"] == 1
    assert report["match_rate"] == 93.75
    entry = report["mismatch_examples"][0]
    assert entry["index"] == 8
    assert entry["baseline"] == "<empty>"
    assert "sum(nums)" in entry["other"]
    # 双侧同空＝字面一致：两轮都零产出，一致就是一致，不是 mismatch
    both_empty = _preds(golden_dir / "opt2.json", base_texts)
    report = _run_compare(
        monkeypatch,
        tmp_path, "--baseline", str(base), "--optimized", str(both_empty)
    )
    assert report["mismatch_count"] == 0
    assert report["match_rate"] == 100.0
    assert report["passed"] is True


def test_unextractable_record_marks_and_counts(golden_dir, tmp_path, monkeypatch):
    """钉（不可提取占位）：记录在而 prediction 键缺席 → None 保位、展示
    ``<unextractable>``、报告落 unextractable_counts 点名——数据面旗与生成差
    在报告里分得开，且「该侧有帧没有产出」不再静默不可见（底座法下各轮
    同位同丢连底座互比都测不出的洞）。
    """
    base = _preds(golden_dir / "base.json", ["a", "b", "c"])
    records = json.loads(base.read_text(encoding="utf-8"))
    del records[1]["prediction"]  # 帧 1 记录在、键缺席
    base.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    opt = _preds(golden_dir / "opt.json", ["a", "b", "c"])
    report = _run_compare(
        monkeypatch,
        tmp_path, "--baseline", str(base), "--optimized", str(opt)
    )
    assert report["mismatch_count"] == 1
    entry = report["mismatch_examples"][0]
    assert entry["index"] == 1
    assert entry["baseline"] == "<unextractable>"
    assert entry["other"] == "b"
    assert report["unextractable_counts"] == {"baseline_r1": 1}
    assert report["match_rate"] == 66.67
