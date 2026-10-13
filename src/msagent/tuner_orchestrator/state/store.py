"""SQLite 控制态与事件流。

分工：**SQLite 是查询与调度索引，磁盘产物是可移交证据**，二者通过 artifact 的
sha256 关联——不能只把状态塞 SQLite（产物无法移交审计），也不能只靠 JSON 目录
扫描（无法高效查询任务与租约）。

``events`` 表追加只读：阶段迁移（含可重放的 predicate_inputs）、任务生命周期、
提案与拒绝、审批、回退、裁决全部落在这里，是 ``tuner events --follow`` 与
``tuner replay`` 的数据源。
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

__all__ = ["SCHEMA_VERSION", "StateStore"]

SCHEMA_VERSION = 1

_DDL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id            TEXT PRIMARY KEY,
    model             TEXT,
    intent_json       TEXT,
    goal_json         TEXT,
    budget_minutes    REAL,
    current_phase     TEXT,
    round_no          INTEGER DEFAULT 1,
    stop_reason       TEXT,
    created_at        TEXT NOT NULL,
    updated_at        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS phases (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id            TEXT NOT NULL,
    phase             TEXT NOT NULL,
    round_no          INTEGER NOT NULL,
    entered_at        TEXT NOT NULL,
    exited_at         TEXT,
    exit_reason       TEXT,
    attempt           INTEGER DEFAULT 1,
    status            TEXT DEFAULT 'active'
);
CREATE INDEX IF NOT EXISTS idx_phases_run ON phases(run_id, phase);

CREATE TABLE IF NOT EXISTS tasks (
    task_id           TEXT PRIMARY KEY,
    run_id            TEXT NOT NULL,
    phase             TEXT NOT NULL,
    round_no          INTEGER NOT NULL,
    kind              TEXT NOT NULL,
    params_json       TEXT,
    state             TEXT NOT NULL,
    attempt           INTEGER DEFAULT 1,
    exit_code         INTEGER,
    error             TEXT,
    error_class       TEXT,
    lease_id          TEXT,
    idempotency_key   TEXT,
    origin            TEXT,
    origin_intent_id  TEXT,
    created_at        TEXT NOT NULL,
    started_at        TEXT,
    finished_at       TEXT
);
CREATE INDEX IF NOT EXISTS idx_tasks_state ON tasks(run_id, state);
CREATE INDEX IF NOT EXISTS idx_tasks_idem ON tasks(idempotency_key);

CREATE TABLE IF NOT EXISTS artifacts (
    artifact_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id            TEXT NOT NULL,
    path              TEXT NOT NULL,
    type              TEXT,
    sha256            TEXT,
    size_bytes        INTEGER,
    schema_id         TEXT,
    produced_by_task  TEXT,
    round_no          INTEGER,
    created_at        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_artifacts_path ON artifacts(run_id, path);

CREATE TABLE IF NOT EXISTS effective_states (
    state_id          TEXT PRIMARY KEY,
    run_id            TEXT NOT NULL,
    round_no          INTEGER NOT NULL,
    action            TEXT,
    source_json       TEXT,
    service_json      TEXT,
    binary_json       TEXT,
    measurement_json  TEXT,
    evidence_json     TEXT,
    created_at        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_effective_run ON effective_states(run_id, round_no);

CREATE TABLE IF NOT EXISTS approvals (
    approval_id       TEXT PRIMARY KEY,
    run_id            TEXT NOT NULL,
    kind              TEXT NOT NULL,
    payload_json      TEXT,
    requested_at      TEXT NOT NULL,
    decided_at        TEXT,
    decision          TEXT,
    decided_by        TEXT
);

CREATE TABLE IF NOT EXISTS events (
    seq               INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id            TEXT NOT NULL,
    ts                TEXT NOT NULL,
    type              TEXT NOT NULL,
    phase             TEXT,
    round_no          INTEGER,
    payload_json      TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_run ON events(run_id, seq);
CREATE INDEX IF NOT EXISTS idx_events_type ON events(run_id, type);

CREATE TABLE IF NOT EXISTS schema_version (
    version           INTEGER NOT NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class StateStore:
    """控制态读写。

    事件同时落 SQLite（供查询）与 ``events/events.jsonl``（供 ``--follow`` 与
    离线消费）——两处写同一条，前者可索引，后者可移交。
    """

    def __init__(self, run_dir: Path, run_id: str) -> None:
        self.run_dir = Path(run_dir)
        self.run_id = run_id
        self.db_path = self.run_dir / "state" / "coordinator.db"
        self.events_path = self.run_dir / "events" / "events.jsonl"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.events_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_DDL)
        self._ensure_version()

    def _ensure_version(self) -> None:
        row = self._conn.execute(
            "SELECT version FROM schema_version LIMIT 1"
        ).fetchone()
        if row is None:
            self._conn.execute(
                "INSERT INTO schema_version(version) VALUES (?)", (SCHEMA_VERSION,)
            )
        elif int(row["version"]) != SCHEMA_VERSION:
            raise RuntimeError(
                f"控制态 schema 版本不匹配：库中 {row['version']}，本构建 {SCHEMA_VERSION}"
                "——拒绝跨版本恢复，请用对应版本处理或新建 run"
            )

    def close(self) -> None:
        self._conn.close()

    # ------------------------------------------------------------ run

    def create_run(
        self,
        *,
        model: str = "",
        intent: dict | None = None,
        goal: dict | None = None,
        budget_minutes: float | None = None,
        phase: str = "INIT",
    ) -> None:
        now = _now()
        self._conn.execute(
            "INSERT OR REPLACE INTO runs(run_id, model, intent_json, goal_json,"
            " budget_minutes, current_phase, round_no, created_at, updated_at)"
            " VALUES (?,?,?,?,?,?,1,?,?)",
            (
                self.run_id,
                model,
                json.dumps(intent or {}, ensure_ascii=False),
                json.dumps(goal or {}, ensure_ascii=False),
                budget_minutes,
                phase,
                now,
                now,
            ),
        )

    def get_run(self) -> dict | None:
        row = self._conn.execute(
            "SELECT * FROM runs WHERE run_id = ?", (self.run_id,)
        ).fetchone()
        return dict(row) if row else None

    def update_run(self, **fields: Any) -> None:
        if not fields:
            return
        fields["updated_at"] = _now()
        assignments = ", ".join(f"{k} = ?" for k in fields)
        self._conn.execute(
            f"UPDATE runs SET {assignments} WHERE run_id = ?",
            (*fields.values(), self.run_id),
        )

    # ------------------------------------------------------------ phases

    def enter_phase(self, phase: str, round_no: int, *, attempt: int = 1) -> None:
        self._conn.execute(
            "INSERT INTO phases(run_id, phase, round_no, entered_at, attempt)"
            " VALUES (?,?,?,?,?)",
            (self.run_id, phase, round_no, _now(), attempt),
        )
        self.update_run(current_phase=phase, round_no=round_no)

    def exit_phase(self, phase: str, exit_reason: str) -> None:
        self._conn.execute(
            "UPDATE phases SET exited_at = ?, exit_reason = ?, status = 'done'"
            " WHERE id = (SELECT MAX(id) FROM phases WHERE run_id = ? AND phase = ?"
            "             AND exited_at IS NULL)",
            (_now(), exit_reason, self.run_id, phase),
        )

    def phase_history(self) -> list[dict]:
        rows = self._conn.execute(
            "SELECT * FROM phases WHERE run_id = ? ORDER BY id", (self.run_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------ tasks

    def insert_task(self, task: dict) -> None:
        columns = (
            "task_id",
            "run_id",
            "phase",
            "round_no",
            "kind",
            "params_json",
            "state",
            "attempt",
            "idempotency_key",
            "origin",
            "origin_intent_id",
            "created_at",
        )
        payload = {
            "task_id": task["task_id"],
            "run_id": self.run_id,
            "phase": task.get("phase", ""),
            "round_no": int(task.get("round_no", 1)),
            "kind": task["kind"],
            "params_json": json.dumps(task.get("params", {}), ensure_ascii=False),
            "state": task.get("state", "queued"),
            "attempt": int(task.get("attempt", 1)),
            "idempotency_key": task.get("idempotency_key"),
            "origin": task.get("origin", "coordinator"),
            "origin_intent_id": task.get("origin_intent_id"),
            "created_at": _now(),
        }
        self._conn.execute(
            f"INSERT OR REPLACE INTO tasks({','.join(columns)})"
            f" VALUES ({','.join('?' * len(columns))})",
            tuple(payload[c] for c in columns),
        )

    def update_task(self, task_id: str, **fields: Any) -> None:
        if not fields:
            return
        assignments = ", ".join(f"{k} = ?" for k in fields)
        self._conn.execute(
            f"UPDATE tasks SET {assignments} WHERE task_id = ? AND run_id = ?",
            (*fields.values(), task_id, self.run_id),
        )

    def get_task(self, task_id: str) -> dict | None:
        row = self._conn.execute(
            "SELECT * FROM tasks WHERE task_id = ? AND run_id = ?",
            (task_id, self.run_id),
        ).fetchone()
        return dict(row) if row else None

    def find_task_by_idempotency(self, key: str) -> dict | None:
        """幂等查询：同 key 的已成功任务可复用结果，不重复执行。"""
        row = self._conn.execute(
            "SELECT * FROM tasks WHERE run_id = ? AND idempotency_key = ?"
            " AND state = 'succeeded' ORDER BY finished_at DESC LIMIT 1",
            (self.run_id, key),
        ).fetchone()
        return dict(row) if row else None

    def tasks_by_state(self, state: str) -> list[dict]:
        rows = self._conn.execute(
            "SELECT * FROM tasks WHERE run_id = ? AND state = ? ORDER BY created_at",
            (self.run_id, state),
        ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------ artifacts

    def record_artifact(
        self,
        path: str,
        *,
        sha256: str = "",
        size_bytes: int = 0,
        type_: str = "",
        schema_id: str = "",
        produced_by_task: str = "",
        round_no: int | None = None,
    ) -> None:
        self._conn.execute(
            "INSERT INTO artifacts(run_id, path, type, sha256, size_bytes, schema_id,"
            " produced_by_task, round_no, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
            (
                self.run_id,
                path,
                type_,
                sha256,
                size_bytes,
                schema_id,
                produced_by_task,
                round_no,
                _now(),
            ),
        )

    def get_artifact(self, path: str) -> dict | None:
        row = self._conn.execute(
            "SELECT * FROM artifacts WHERE run_id = ? AND path = ?"
            " ORDER BY artifact_id DESC LIMIT 1",
            (self.run_id, path),
        ).fetchone()
        return dict(row) if row else None

    # ------------------------------------------------------------ effective state

    def record_effective_state(self, state: dict) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO effective_states(state_id, run_id, round_no, action,"
            " source_json, service_json, binary_json, measurement_json, evidence_json,"
            " created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                state["state_id"],
                self.run_id,
                int(state.get("round_no", 0)),
                state.get("action", ""),
                json.dumps(state.get("source", {}), ensure_ascii=False),
                json.dumps(state.get("service", {}), ensure_ascii=False),
                json.dumps(state.get("binary", []), ensure_ascii=False),
                json.dumps(state.get("measurement", {}), ensure_ascii=False),
                json.dumps(state.get("evidence", []), ensure_ascii=False),
                _now(),
            ),
        )

    def latest_effective_state(self) -> dict | None:
        row = self._conn.execute(
            "SELECT * FROM effective_states WHERE run_id = ?"
            " ORDER BY round_no DESC, created_at DESC LIMIT 1",
            (self.run_id,),
        ).fetchone()
        if row is None:
            return None
        data = dict(row)
        for key in ("source", "service", "binary", "measurement", "evidence"):
            raw = data.pop(f"{key}_json", None)
            data[key] = json.loads(raw) if raw else ({} if key != "binary" else [])
        return data

    # ------------------------------------------------------------ approvals

    def request_approval(self, approval_id: str, kind: str, payload: dict) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO approvals(approval_id, run_id, kind, payload_json,"
            " requested_at) VALUES (?,?,?,?,?)",
            (
                approval_id,
                self.run_id,
                kind,
                json.dumps(payload, ensure_ascii=False),
                _now(),
            ),
        )

    def decide_approval(
        self, approval_id: str, decision: str, by: str = "user"
    ) -> None:
        self._conn.execute(
            "UPDATE approvals SET decided_at = ?, decision = ?, decided_by = ?"
            " WHERE approval_id = ? AND run_id = ?",
            (_now(), decision, by, approval_id, self.run_id),
        )

    def pending_approvals(self) -> list[dict]:
        rows = self._conn.execute(
            "SELECT * FROM approvals WHERE run_id = ? AND decided_at IS NULL"
            " ORDER BY requested_at",
            (self.run_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------ events

    def append_event(
        self,
        event_type: str,
        payload: dict[str, Any],
        *,
        phase: str = "",
        round_no: int | None = None,
    ) -> int:
        """追加事件——同时写 SQLite（可索引）与 jsonl（可移交/可 follow）。"""
        ts = _now()
        cursor = self._conn.execute(
            "INSERT INTO events(run_id, ts, type, phase, round_no, payload_json)"
            " VALUES (?,?,?,?,?,?)",
            (
                self.run_id,
                ts,
                event_type,
                phase,
                round_no,
                json.dumps(payload, ensure_ascii=False),
            ),
        )
        line = json.dumps(
            {
                "seq": cursor.lastrowid,
                "ts": ts,
                "type": event_type,
                "phase": phase,
                "round_no": round_no,
                "payload": payload,
            },
            ensure_ascii=False,
        )
        with self.events_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        return int(cursor.lastrowid or 0)

    def events(
        self, *, since_seq: int = 0, event_type: str | None = None, limit: int = 1000
    ) -> list[dict]:
        sql = "SELECT * FROM events WHERE run_id = ? AND seq > ?"
        args: list[Any] = [self.run_id, since_seq]
        if event_type:
            sql += " AND type = ?"
            args.append(event_type)
        sql += " ORDER BY seq LIMIT ?"
        args.append(limit)
        rows = self._conn.execute(sql, tuple(args)).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["payload"] = json.loads(item.pop("payload_json") or "{}")
            result.append(item)
        return result
