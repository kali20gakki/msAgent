"""以现役控制态验证事件镜像的中断残留。"""

from __future__ import annotations

import json
from pathlib import Path

from replay_harness import load_events
from msagent.tuner_orchestrator.state.store import StateStore


def _run(tmp_path: Path) -> tuple[Path, StateStore]:
    run_dir = tmp_path / "run"
    store = StateStore(run_dir, "run")
    store.create_run(model="demo")
    return run_dir, store


def test_torn_jsonl_tail_is_reported_and_discarded(tmp_path):
    run_dir, store = _run(tmp_path)
    try:
        store.append_event("audit", {"id": 1})
        store.append_event("audit", {"id": 2})
        original = store.events(event_type="audit")
    finally:
        store.close()
    path = run_dir / "events" / "events.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"seq":')
    events, truncated = load_events(run_dir)
    actual = [event for event in events if event.get("type") == "audit"]
    assert truncated is True
    assert [row["seq"] for row in actual] == [row["seq"] for row in original]
    assert [row["payload"]["id"] for row in actual] == [1, 2]


def test_sqlite_and_jsonl_mismatch_keeps_each_record_intact(tmp_path):
    run_dir, store = _run(tmp_path)
    try:
        store.append_event("audit", {"id": 1})
        store.append_event("audit", {"id": 2})
        database = store.events(event_type="audit")
    finally:
        store.close()
    path = run_dir / "events" / "events.jsonl"
    records = path.read_text(encoding="utf-8").splitlines()
    assert json.loads(records[-1])["payload"]["id"] == 2
    path.write_text("\n".join(records[:-1]) + "\n", encoding="utf-8")
    events, truncated = load_events(run_dir)
    jsonl_audits = [event for event in events if event.get("type") == "audit"]
    assert not truncated
    assert [row["payload"]["id"] for row in database] == [1, 2]
    assert [row["payload"]["id"] for row in jsonl_audits] == [1]
    assert database[0]["seq"] == jsonl_audits[0]["seq"]
