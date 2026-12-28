"""代码身份与失败计数分段的用例。

这组用例守的是一次完整白跑的教训：防护在仓库里、在位、唯一，而真机上照样被绕过，
因为跑着的那份代码不是仓库那份。两个要点必须被钉住：

1. **身份在进程内只算一次。** 否则这个模块会亲手制造它要抓的那种错判——tick 时去
   哈希磁盘，算出的是新文件的身份，而跑着的是旧逻辑。
2. **降级一律朝"多算"。** 算不出身份时失败计数照常累积。反方向（每次算出新身份）
   会让那道护栏静默失效，而失效的护栏不报错。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tuner.state import codeid


@pytest.fixture(autouse=True)
def _clean_cache():
    """每个用例前后都清缓存——否则用例之间会串味，而串味的方向恰好是"看起来对"。"""
    codeid.reset_cache()
    yield
    codeid.reset_cache()


# ---------------------------------------------------------------- compute


def test_compute_returns_stable_identity():
    """同一份代码连算两次（跨缓存）结果相同。"""
    first = codeid._compute_uncached()
    second = codeid._compute_uncached()
    assert first["code_id"] == second["code_id"]
    assert first["code_id"] != codeid.UNKNOWN
    assert first["files"] > 0
    assert first["bytes"] > 0


def test_compute_covers_both_top_level_packages():
    """身份覆盖两个顶层包（编排器＋外部 agent 面），而非当前工作目录。"""
    import domain_agents
    import tuner

    info = codeid.compute()
    tuner_root = str(Path(tuner.__file__).resolve().parent)
    agents_root = str(Path(domain_agents.__file__).resolve().parent)
    assert tuner_root in info["package"] and agents_root in info["package"]
    assert info["package"].count("+") == 1


def test_compute_is_cached_within_process():
    """**进程内只算一次。** 这是正确性要求：身份要贴近 import 时刻。"""
    first = codeid.compute()
    calls = {"n": 0}
    real = codeid._compute_uncached

    def counting():
        calls["n"] += 1
        return real()

    codeid._compute_uncached = counting  # type: ignore[assignment]
    try:
        second = codeid.compute()
    finally:
        codeid._compute_uncached = real  # type: ignore[assignment]
    assert calls["n"] == 0, "第二次调用不该重算——重算就会取到当前磁盘而非 import 时刻"
    assert second["code_id"] == first["code_id"]


def test_compute_returns_a_copy():
    """返回的是副本：调用方改了它不该污染缓存。"""
    first = codeid.compute()
    first["code_id"] = "tampered"
    assert codeid.compute()["code_id"] != "tampered"


def test_unknown_is_a_fixed_value():
    """哨兵必须是**固定**值——随机或带时间戳的哨兵会让每次比较都判"代码变了"。"""
    assert codeid.UNKNOWN == "unknown"
    assert codeid.UNKNOWN == codeid.UNKNOWN


# ---------------------------------------------------------------- observe


def _info(code_id: str) -> dict:
    return {"code_id": code_id, "package": "/p", "files": 3, "bytes": 9}


def test_observe_first_time_sets_boundary(tmp_path, monkeypatch):
    """记录文件不存在也算变化并落分界点——文件缺失本身就是"代码换过"的证据。"""
    monkeypatch.setattr(codeid, "compute", lambda: _info("aaaa"))
    result = codeid.observe(tmp_path, now="2026-10-22T06:00:00+00:00")
    assert result["changed"] is True
    assert result["previous"] == ""
    assert result["since"] == "2026-10-22T06:00:00+00:00"


def test_observe_same_identity_keeps_boundary(tmp_path, monkeypatch):
    """身份没变时沿用原分界点，不把它推到现在——推了等于每次 resume 都赦免一轮。"""
    monkeypatch.setattr(codeid, "compute", lambda: _info("aaaa"))
    codeid.observe(tmp_path, now="2026-10-22T06:00:00+00:00")
    again = codeid.observe(tmp_path, now="2026-10-22T07:00:00+00:00")
    assert again["changed"] is False
    assert again["since"] == "2026-10-22T06:00:00+00:00"


def test_observe_change_moves_boundary(tmp_path, monkeypatch):
    """换了代码就把分界点挪到现在，并记下上一份身份。"""
    monkeypatch.setattr(codeid, "compute", lambda: _info("aaaa"))
    codeid.observe(tmp_path, now="2026-10-22T06:00:00+00:00")
    monkeypatch.setattr(codeid, "compute", lambda: _info("bbbb"))
    result = codeid.observe(tmp_path, now="2026-10-22T08:00:00+00:00")
    assert result["changed"] is True
    assert result["previous"] == "aaaa"
    assert result["since"] == "2026-10-22T08:00:00+00:00"


def test_observe_records_history(tmp_path, monkeypatch):
    """历史可查："这个 run 期间换过几次代码"是排查时的第一个问题。"""
    for ident, when in (("aaaa", "06"), ("bbbb", "07"), ("cccc", "08")):
        monkeypatch.setattr(codeid, "compute", lambda i=ident: _info(i))
        codeid.observe(tmp_path, now=f"2026-10-22T{when}:00:00+00:00")
    data = json.loads(codeid.state_path(tmp_path).read_text(encoding="utf-8"))
    assert [item["code_id"] for item in data["history"]] == ["aaaa", "bbbb", "cccc"]
    assert data["history"][-1]["previous"] == "bbbb"


def test_observe_history_is_bounded(tmp_path, monkeypatch):
    """历史有上限——无界增长没有意义。"""
    for n in range(codeid.MAX_HISTORY + 10):
        monkeypatch.setattr(codeid, "compute", lambda i=n: _info(f"id{i:04d}"))
        codeid.observe(tmp_path, now=f"2026-10-22T06:00:{n % 60:02d}+00:00")
    data = json.loads(codeid.state_path(tmp_path).read_text(encoding="utf-8"))
    assert len(data["history"]) == codeid.MAX_HISTORY


def test_observe_unknown_sets_no_boundary(tmp_path, monkeypatch):
    """**算不出身份时不赦免任何东西。** 这是降级方向：拿不准就多算。"""
    monkeypatch.setattr(codeid, "compute", lambda: _info(codeid.UNKNOWN))
    result = codeid.observe(tmp_path, now="2026-10-22T06:00:00+00:00")
    assert result["since"] == ""


def test_observe_unknown_twice_is_not_a_change(tmp_path, monkeypatch):
    """两次都算不出来要判"没变"——若判"变了"，护栏就在每次 resume 时被清零。"""
    monkeypatch.setattr(codeid, "compute", lambda: _info(codeid.UNKNOWN))
    codeid.observe(tmp_path, now="2026-10-22T06:00:00+00:00")
    again = codeid.observe(tmp_path, now="2026-10-22T07:00:00+00:00")
    assert again["changed"] is False


def test_observe_tolerates_corrupt_record(tmp_path, monkeypatch):
    """记录文件坏了按"没有记录"处理，不抛——它不该挡住一个 tick。"""
    path = codeid.state_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{ not json", encoding="utf-8")
    monkeypatch.setattr(codeid, "compute", lambda: _info("aaaa"))
    result = codeid.observe(tmp_path, now="2026-10-22T06:00:00+00:00")
    assert result["changed"] is True


def test_observe_tolerates_non_dict_record(tmp_path, monkeypatch):
    """记录文件是合法 JSON 但不是对象时同样按"没有记录"处理。"""
    path = codeid.state_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("[1, 2, 3]", encoding="utf-8")
    monkeypatch.setattr(codeid, "compute", lambda: _info("aaaa"))
    assert codeid.observe(tmp_path, now="2026-10-22T06:00:00+00:00")["changed"] is True


# ---------------------------------------------------------------- 记录按分界点筛选


def _row(finished: str | None = None, created: str | None = None) -> dict:
    row: dict = {"kind": "op.baseline"}
    if finished is not None:
        row["finished_at"] = finished
    if created is not None:
        row["created_at"] = created
    return row


def test_failures_since_empty_boundary_counts_all():
    """没有分界点时全算——降级方向。"""
    rows = [_row("2026-10-22T01:00:00+00:00"), _row("2026-10-22T09:00:00+00:00")]
    assert len(codeid.rows_since(rows, "")) == 2


def test_failures_since_excludes_older_rows():
    """这是真机那四次失败被赦免的机制：它们早于安装时刻。"""
    rows = [
        _row("2026-10-22T04:16:35+00:00"),
        _row("2026-10-22T04:16:36+00:00"),
        _row("2026-10-22T04:16:37+00:00"),
        _row("2026-10-22T04:25:21+00:00"),
        _row("2026-10-22T06:00:00+00:00"),
    ]
    kept = codeid.rows_since(rows, "2026-10-22T05:08:21+00:00")
    assert len(kept) == 1
    assert kept[0]["finished_at"] == "2026-10-22T06:00:00+00:00"


def test_failures_since_boundary_is_inclusive():
    """正好落在分界点上的算进来——分界点之后的代码产出的失败要计入。"""
    rows = [_row("2026-10-22T05:00:00+00:00")]
    assert len(codeid.rows_since(rows, "2026-10-22T05:00:00+00:00")) == 1


def test_failures_since_falls_back_to_created_at():
    """没跑完就没有 ``finished_at``，退到 ``created_at``。"""
    rows = [_row(created="2026-10-22T01:00:00+00:00")]
    assert codeid.rows_since(rows, "2026-10-22T05:00:00+00:00") == []


def test_failures_since_counts_unparseable_rows():
    """**时刻不可信时计入。** 不可信的时候要选严的那一侧。"""
    rows = [_row("not a timestamp"), _row(), _row(created="")]
    assert len(codeid.rows_since(rows, "2026-10-22T05:00:00+00:00")) == 3


def test_failures_since_unparseable_boundary_counts_all():
    """分界点本身解析不了时全算，而不是全不算。"""
    rows = [_row("2026-10-22T01:00:00+00:00")]
    assert len(codeid.rows_since(rows, "garbage")) == 1


# ---------------------------------------------------------------- describe


def test_describe_states_its_coverage():
    """输出要说清覆盖范围——看到一串哈希的人会默认它管全部代码。"""
    text = codeid.describe(_info("aaaa"))
    assert "skill" in text, "不说清 skill 脚本不计入，这个身份就会被当成全代码指纹"


def test_describe_warns_on_unknown():
    """算不出身份是要被看见的，不能静默。"""
    text = codeid.describe(_info(codeid.UNKNOWN))
    assert "⚠" in text and "赦免" in text


def test_describe_shows_boundary_when_present():
    text = codeid.describe({**_info("aaaa"), "since": "", "changed": False})
    assert "全部历史" in text
