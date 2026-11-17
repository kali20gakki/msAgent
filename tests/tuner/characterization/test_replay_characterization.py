"""历史语料按档案读取；现役流程不复算已删除的算子状态机。"""

from __future__ import annotations

import json

import corpus_registry
from replay_harness import load_events, terminal_facts


def test_corpus_registry_is_consistent():
    corpus_registry.assert_registry_consistent()


def test_archived_events_and_terminal_match_frozen_facts(fixture_dir):
    """旧 run 的事件字节与终态仍可读取，但不宣称旧决策可用现役代码复算。"""
    events, truncated = load_events(fixture_dir)
    golden_path = corpus_registry.GOLDEN_DIR / f"{fixture_dir.name}.json"
    assert golden_path.is_file()
    golden = json.loads(golden_path.read_text(encoding="utf-8"))
    assert truncated == golden["truncated_tail"]
    assert terminal_facts(fixture_dir) == golden["terminal"]
    assert [event["seq"] for event in events] == sorted(event["seq"] for event in events)
    assert any(event.get("type") == "phase_decision" for event in events)
