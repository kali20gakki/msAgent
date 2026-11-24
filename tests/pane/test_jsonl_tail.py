"""A tail of an append-only JSONL file: the four things that actually happen to one."""

from __future__ import annotations

import json
import os
from pathlib import Path

from bridge.jsonl_tail import JsonlTail


def _append(path: Path, records: list[dict]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def test_a_record_is_read_once_and_only_when_its_line_is_whole(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    path.write_text('{"a":1}\n{"a":2', encoding="utf-8")

    tail = JsonlTail(path)
    first = tail.read()

    assert [record["a"] for record in first.records] == [1], "a half line is not a record yet"
    assert not first.truncated

    # The rest of the line arrives: the same record, read once, whole.
    with path.open("a", encoding="utf-8") as handle:
        handle.write("}\n")

    second = tail.read()

    assert [record["a"] for record in second.records] == [2]
    assert tail.read().records == []


def test_a_bad_line_is_skipped_and_counted_and_the_rest_still_arrive(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    path.write_text('{"a":1}\nnot json\n{"a":3}\n', encoding="utf-8")

    read = JsonlTail(path).read()

    assert [record["a"] for record in read.records] == [1, 3]
    assert read.skipped == 1


def test_a_file_that_shrank_is_read_again_from_the_start(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    _append(path, [{"a": 1}, {"a": 2}])

    tail = JsonlTail(path)
    assert len(tail.read().records) == 2

    # Another run replaced the file: a smaller one, at the same path.
    path.write_text('{"a":9}\n', encoding="utf-8")
    read = tail.read()

    assert read.truncated is True
    assert [record["a"] for record in read.records] == [9]


def test_a_file_that_is_not_there_yet_is_not_an_error(tmp_path: Path) -> None:
    tail = JsonlTail(tmp_path / "later.jsonl")
    assert tail.read().is_missing is True

    (tmp_path / "later.jsonl").write_text('{"a":1}\n', encoding="utf-8")
    assert [record["a"] for record in tail.read().records] == [1]


def test_seek_to_end_shows_what_happens_next_not_the_history(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    _append(path, [{"a": 1}, {"a": 2}])

    tail = JsonlTail(path)
    tail.seek_to_end()
    assert tail.read().records == []

    _append(path, [{"a": 3}])
    assert [record["a"] for record in tail.read().records] == [3]


def test_a_big_file_is_read_in_parts_and_none_of_it_lost(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    _append(path, [{"a": index} for index in range(50)])

    tail = JsonlTail(path, max_bytes=100)
    seen: list[int] = []
    rounds = 0

    while rounds < 100:
        read = tail.read()
        seen.extend(record["a"] for record in read.records)
        rounds += 1

        if not read.is_partial:
            break

    assert seen == list(range(50))
    assert rounds > 1, "the cap must actually cap"


def test_a_replaced_inode_is_read_again(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    _append(path, [{"a": 1}])

    tail = JsonlTail(path)
    tail.read()

    # Replace by rename: same path, a different file.
    other = tmp_path / "events.next"
    other.write_text('{"a":7}\n', encoding="utf-8")
    os.replace(other, path)

    read = tail.read()
    assert read.truncated is True
    assert [record["a"] for record in read.records] == [7]
