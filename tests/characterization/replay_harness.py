"""读取归档事件与终态事实的只读工具。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

def load_events(run_dir: Path) -> tuple[list[dict[str, Any]], bool]:
    """入：语料目录。出：``(事件列表, 尾行是否残缺截断)``。

    只认 ``events/events.jsonl``（SQLite 镜像不读——两处同写同源，jsonl 才是
    可移交的档案面）。残缺尾行＝在飞快照的 torn write，丢弃并如实上报。
    """
    path = Path(run_dir) / "events" / "events.jsonl"
    events: list[dict[str, Any]] = []
    truncated = False
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                truncated = True
                break
            if isinstance(item, dict):
                events.append(item)
    return events, truncated


def terminal_facts(run_dir: Path) -> dict[str, Any]:
    """出：``state/phase.json`` 的终态事实（golden 的终态段）。

    逐项带缺席保护：语料裁剪过的档（或残缺快照）缺件照实记 ``None``/缺席，
    不让装载面炸——事实是什么就记什么。
    """
    run_dir = Path(run_dir)
    facts: dict[str, Any] = {}
    phase_json = run_dir / "state" / "phase.json"
    if phase_json.is_file():
        try:
            data = json.loads(phase_json.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = None
        if isinstance(data, dict):
            history = data.get("history") or []
            facts["phase"] = data.get("phase")
            facts["round_no"] = data.get("round_no")
            facts["stop_reason"] = data.get("stop_reason")
            facts["history_len"] = len(history)
            tail = history[-1] if history else None
            facts["history_tail"] = (
                {
                    "from": tail.get("from"),
                    "to": tail.get("to"),
                    "reason": tail.get("reason"),
                    "round_no": tail.get("round_no"),
                }
                if isinstance(tail, dict)
                else tail
            )
    facts["final_report_present"] = (run_dir / "final_report.md").is_file()
    return facts
