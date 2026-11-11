"""控制态的持久化：run 元信息、阶段历史、任务、产物索引、生效态、审批、事件。

**存储分工**：SQLite 保存可查询的索引（任务状态、租约归属、审批进度），磁盘产物
保存可移交的证据（JSON、日志、报告），两者通过产物的 sha256 相互关联。

**事件双写**：每条事件同时写入 SQLite 的 events 表与 ``events/events.jsonl``。
前者支持按类型与序号查询，后者支持 ``tuner events --follow`` 实时跟随与离线消费。
阶段迁移事件携带判定输入，是 ``tuner replay`` 复算历史结论的数据来源。

**两项约束**：幂等查询仅匹配已成功的任务，失败结果不得被复用；库中 schema 版本与
当前代码不一致时拒绝打开，因为判定语义可能已变更。
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from msagent.tuner_orchestrator.state import migration

__all__ = ["SCHEMA_VERSION", "StateStore"]

SCHEMA_VERSION = 2

# 并发访问的忙等时长。控制态现在会被多方同时打开（协调器、只读命令、暴露
# emit_intent 的 MCP 服务），短暂的写冲突靠忙等化解而不是立刻抛 database is locked。
BUSY_TIMEOUT_SEC = 30.0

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
    metrics_json      TEXT,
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

-- 任务序号预留计数器（11-08 件2）。序号在 route 期分配、任务行到 drain 期才
-- 落库，中间隔着通道的 pending 缓冲——按行数推算下一个序号会撞号，两条同
-- kind 意图拿到同一个 task_id 后 INSERT OR REPLACE 把先落库那条的终态洗掉
-- （真机 r2 op.plan-0036：13:00 succeeded 落终稿、13:09 同号重放带旧判据
-- 静默覆盖回旧版，attempt-9 才自诊出来）。计数器在分配时即持久化：跨
-- pending、跨进程、跨 resume 重启都不回退。老库不开销面——建表走
-- CREATE TABLE IF NOT EXISTS，首次取号时从既有任务行反解最大序号补种。
CREATE TABLE IF NOT EXISTS task_seq (
    round_no          INTEGER PRIMARY KEY,
    next_seq          INTEGER NOT NULL
);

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
        """入：``run_dir`` run 目录（库与事件落在其 ``state/`` 与 ``events/`` 下）、
        ``run_id`` run 标识。出：无（建库建表；schema 版本不符时抛 RuntimeError）。
        """
        # resolve 与 coordinator/freeze 的 run_dir 口径对齐：真机以 CWD 相对路径
        # 起 run，库、事件与下游（如 effective_projection_params 的推算）自此
        # 一律拿绝对路径
        self.run_dir = Path(run_dir).resolve()
        self.run_id = run_id
        self.db_path = self.run_dir / "state" / "coordinator.db"
        self.events_path = self.run_dir / "events" / "events.jsonl"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.events_path.parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False：同一连接跨线程用（脊柱线程开库、MCP 会话
        # 线程派发工具调用时读写）。Python 3.11 的 sqlite3.threadsafety=3
        # （serialized，驱动层自带锁），跨线程共享连接安全；WAL+busy_timeout
        # 已按多进程姿态配置（见 _configure_concurrency）。
        self._conn = sqlite3.connect(
            self.db_path,
            isolation_level=None,
            timeout=BUSY_TIMEOUT_SEC,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._configure_concurrency()
        self._conn.executescript(_DDL)
        self._ensure_version()
        # 读时迁移链的走链入口（v7 S0 基架注记的升级位，S3f 首个真实迁移落位）：
        # 凡读 run 必先开库，故这里是全装载面（coordinator / CLI / MCP）的
        # chokepoint——打开库之后按戳走链（先备后改→变换→新戳→记账，见
        # migration.migrate_run_dir）。迁移事件经 append_event 落进本 run 的
        # 事件流（from/to/备份位置/改造事实）；拒新读响亮（NewerFormatError /
        # FormatStampError 在装载面向上传播＝本构建拒解读，无静默降级）。
        # 无戳＝v0（迁移纪元前的存量 run）——走链升到当前版；已到位＝零写
        # 副作（重开 N 次也不落一个字节）。
        self.format_version = migration.migrate_run_dir(
            self.run_dir,
            on_event=self.append_event,
        )

    def _configure_concurrency(self) -> None:
        """开 WAL 与忙等，使控制态可被多个进程同时打开。

        入：无。出：无（设置失败不抛——拿不到 WAL 时退回默认模式仍能单进程工作）。

        **为什么需要**：控制态原先假定只有协调器一个使用者。现在至少有三方要开它——
        协调器（读写）、``tuner status`` / ``handoff-prompt``（只读）、以及把
        ``emit_intent`` 暴露给 AI 会话的 MCP 服务（写 intent 事件）。默认的 rollback
        日志模式下，一个写者会把读者一起挡住；而不设 ``busy_timeout`` 时并发访问直接
        抛 ``database is locked`` 而非等待。

        WAL 允许"一个写者 + 多个读者"并存，忙等让短暂的写冲突自行化解。两者都不能
        让两个写者同时写——那仍是要靠纪律（协调器在交接期间处于等待态，不写库）。
        """
        try:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute(f"PRAGMA busy_timeout={int(BUSY_TIMEOUT_SEC * 1000)}")
            # 同步级别降一档：WAL 下 NORMAL 已能保证崩溃后不损坏，而每次提交都 fsync
            # 会让逐条写事件变得很慢（本控制面每 tick 写多条）
            self._conn.execute("PRAGMA synchronous=NORMAL")
        except sqlite3.DatabaseError:
            # 网络文件系统等不支持 WAL 的场合：退回默认模式，单进程仍可用
            pass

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
        """入：无。出：无（关闭数据库连接）。"""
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
        """入：``model`` 模型标识、``intent`` 意图字典（mode/goal/constraints 等，
        整体序列化入库）、``goal`` 目标字典、``budget_minutes`` 总预算分钟数、
        ``phase`` 初始阶段。出：无（写入 runs 表，同 run_id 重复调用会覆盖）。
        """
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
        """入：无。出：runs 表该 run 的整行（含 intent_json 等原始字符串），
        不存在返回 None。
        """
        row = self._conn.execute(
            "SELECT * FROM runs WHERE run_id = ?", (self.run_id,)
        ).fetchone()
        return dict(row) if row else None

    def update_run(self, **fields: Any) -> None:
        """入：``**fields`` 要更新的 runs 表列（如 ``current_phase="PROFILE"``、
        ``stop_reason="stop_goal_reached"``）。出：无（自动刷新 updated_at）。
        """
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
        """入：``phase`` 阶段名、``round_no`` 轮号、``attempt`` 第几次进入
        （自环重试时递增）。出：无（追加 phases 行并同步 runs 的当前阶段）。
        """
        self._conn.execute(
            "INSERT INTO phases(run_id, phase, round_no, entered_at, attempt)"
            " VALUES (?,?,?,?,?)",
            (self.run_id, phase, round_no, _now(), attempt),
        )
        self.update_run(current_phase=phase, round_no=round_no)

    def exit_phase(self, phase: str, exit_reason: str) -> None:
        """入：``phase`` 阶段名、``exit_reason`` 退出原因（``ExitReason`` 常量）。
        出：无（给该阶段最近一条未退出的记录补 exited_at 与原因）。
        """
        self._conn.execute(
            "UPDATE phases SET exited_at = ?, exit_reason = ?, status = 'done'"
            " WHERE id = (SELECT MAX(id) FROM phases WHERE run_id = ? AND phase = ?"
            "             AND exited_at IS NULL)",
            (_now(), exit_reason, self.run_id, phase),
        )

    def phase_history(self) -> list[dict]:
        """入：无。出：该 run 的全部阶段记录，按进入顺序排列（供报告与复盘）。"""
        rows = self._conn.execute(
            "SELECT * FROM phases WHERE run_id = ? ORDER BY id", (self.run_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------ tasks

    def insert_task(self, task: dict) -> bool:
        """入：``task`` 任务字典，必填 ``task_id`` / ``kind``；可选 ``phase``、
        ``round_no``、``params``（执行参数，序列化入库）、``state``（默认 queued）、
        ``idempotency_key``（幂等键，复用已成功结果用）、``origin``
        （coordinator=直派 / agent=AI 提案，字面常量在
        ``intents.router.AGENT_ORIGIN``）、``origin_intent_id``（提案溯源）。
        出：是否真的插入（``task_id`` 已存在返回 False，**不覆盖**）。

        任务行 append-only（11-08 件2）：旧实现 INSERT OR REPLACE，同 id 重提
        把先落库那条的 params/终态/finished_at 整行洗掉——真机 r2 的 op.plan-
        0036 被同号重放带旧判据覆盖，审计与效果双双回退且无痕。终态行从此
        只增不改，重放的处置权交调用方（见 Dispatcher.submit 的拒收事件）。
        """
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
        try:
            self._conn.execute(
                f"INSERT INTO tasks({','.join(columns)})"
                f" VALUES ({','.join('?' * len(columns))})",
                tuple(payload[c] for c in columns),
            )
        except sqlite3.IntegrityError:
            return False
        return True

    def next_task_seq(self, round_no: int) -> int:
        """入：``round_no`` 轮号。出：本轮下一个任务序号（**预留式**：调用即占用，
        任务行可以晚到）。

        序号分配点在 route 期（task_id 要当场回给提案方），而任务行到 drain 期
        才落库，中间隔着通道 pending 缓冲——旧实现按 ``tasks_by_round`` 行数推算，
        缓冲里的任务不可见，同批第二条同 kind 意图拿到同一个序号＝同一个
        task_id。本计数器把「已分配」与「已落库」解耦：分配时即持久化，行不来
        序号也不回退（可能留洞——任务被拒收或提案作废，洞无害，唯一性才是
        要守的）。跨进程由 BEGIN IMMEDIATE 的写锁串行化。

        老库兼容：该轮第一次取号时从既有任务行的 id 尾段反解最大序号补种，
        新一轮从 1 起。
        """
        try:
            self._conn.execute("BEGIN IMMEDIATE")
            cursor = self._conn.execute(
                "UPDATE task_seq SET next_seq = next_seq + 1 WHERE round_no = ?",
                (round_no,),
            )
            if cursor.rowcount:
                row = self._conn.execute(
                    "SELECT next_seq FROM task_seq WHERE round_no = ?", (round_no,)
                ).fetchone()
                value = int(row["next_seq"]) - 1
            else:
                value = self._max_task_seq(round_no) + 1
                self._conn.execute(
                    "INSERT INTO task_seq(round_no, next_seq) VALUES(?, ?)",
                    (round_no, value + 1),
                )
            self._conn.execute("COMMIT")
            return value
        except sqlite3.DatabaseError:
            self._conn.execute("ROLLBACK")
            raise

    def _max_task_seq(self, round_no: int) -> int:
        """入：``round_no`` 轮号。出：该轮既有任务行 id 里的最大序号（无行/不可
        解析为 0）。

        只服务 :meth:`next_task_seq` 的老库补种。id 形如 ``r003-op.plan-0036``，
        取最后一个 ``-`` 之后的数字段；手工播种的非标准 id 解析失败即跳过
        （严侧：宁可从更大的序号起，不可回撞已有行）。
        """
        rows = self._conn.execute(
            "SELECT task_id FROM tasks WHERE run_id = ? AND round_no = ?",
            (self.run_id, round_no),
        ).fetchall()
        best = 0
        for row in rows:
            tail = str(row["task_id"]).rsplit("-", 1)[-1]
            try:
                best = max(best, int(tail))
            except ValueError:
                continue
        return best

    def update_task(self, task_id: str, **fields: Any) -> None:
        """入：``task_id``、``**fields`` 要更新的 tasks 表列（如
        ``state="succeeded"``、``exit_code=0``、``error_class="crash"``）。
        出：无。
        """
        if not fields:
            return
        assignments = ", ".join(f"{k} = ?" for k in fields)
        self._conn.execute(
            f"UPDATE tasks SET {assignments} WHERE task_id = ? AND run_id = ?",
            (*fields.values(), task_id, self.run_id),
        )

    def get_task(self, task_id: str) -> dict | None:
        """入：``task_id``。出：该任务整行，不存在返回 None。"""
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
        """入：``state`` 任务状态（queued / running / succeeded / failed / cancelled）。
        出：该状态的全部任务，按创建时间排列。
        """
        rows = self._conn.execute(
            "SELECT * FROM tasks WHERE run_id = ? AND state = ? ORDER BY created_at",
            (self.run_id, state),
        ).fetchall()
        return [dict(r) for r in rows]

    def tasks_by_round(self, round_no: int) -> list[dict]:
        """入：``round_no`` 轮号。出：该轮的全部任务（含各状态），按创建时间排列。

        **不要**据此推算下一个任务序号（旧做法 ``len(...)+1``）——序号在 route
        期分配、行到 drain 期才落库，按行数算会撞号，取号一律走
        :meth:`next_task_seq`。
        """
        rows = self._conn.execute(
            "SELECT * FROM tasks WHERE run_id = ? AND round_no = ? ORDER BY created_at",
            (self.run_id, round_no),
        ).fetchall()
        return [dict(r) for r in rows]

    def record_task_metrics(self, task_id: str, metrics: dict) -> None:
        """入：``task_id``、``metrics`` 执行器返回的结构化指标。出：无。

        指标随任务行存放而非只进事件流：后续步骤需要读取前序结果（如采集落盘的
        原始数据目录名由服务侧生成，无法预先推算），按任务查询比翻事件流直接。
        """
        self._conn.execute(
            "UPDATE tasks SET metrics_json = ? WHERE task_id = ? AND run_id = ?",
            (
                json.dumps(metrics, ensure_ascii=False, default=str),
                task_id,
                self.run_id,
            ),
        )

    def task_metrics(self, task_id: str) -> dict:
        """入：``task_id``。出：该任务的指标字典；未记录或内容非法时为空字典。"""
        row = self._conn.execute(
            "SELECT metrics_json FROM tasks WHERE task_id = ? AND run_id = ?",
            (task_id, self.run_id),
        ).fetchone()
        if not row or not row["metrics_json"]:
            return {}
        try:
            data = json.loads(row["metrics_json"])
        except json.JSONDecodeError:
            return {}
        return data if isinstance(data, dict) else {}

    def task_metric(self, task_id: str, key: str) -> Any:
        """入：``task_id``、``key`` 指标名。出：该指标值；不存在时为 None。"""
        return self.task_metrics(task_id).get(key)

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
        """入：``path`` run 目录内的相对路径、``sha256`` 内容摘要、``size_bytes``
        字节数、``type_`` 产物类型（json/log/csv…）、``schema_id`` 契约标识、
        ``produced_by_task`` 产出任务、``round_no`` 所属轮。
        出：无（追加登记，同路径多次登记保留历史，查询取最新）。
        """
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
        """入：``path`` 相对路径。出：该产物**最近一次**登记记录（含 sha256），
        未登记过返回 None。
        """
        row = self._conn.execute(
            "SELECT * FROM artifacts WHERE run_id = ? AND path = ?"
            " ORDER BY artifact_id DESC LIMIT 1",
            (self.run_id, path),
        ).fetchone()
        return dict(row) if row else None

    def artifacts_by_round(self, round_no: int) -> list[dict]:
        """入：``round_no`` 轮号。出：该轮登记的产物，每个路径只取**最近一次**登记。

        只取最近一次：同路径多次登记保留历史（产物被重写是正常的），而校验要比的
        是当前内容与**最后一次登记**是否一致——拿历史记录比会把正常的重写判成篡改。
        """
        rows = self._conn.execute(
            "SELECT * FROM artifacts WHERE run_id = ? AND round_no = ?"
            " ORDER BY artifact_id DESC",
            (self.run_id, round_no),
        ).fetchall()
        latest: dict[str, dict] = {}
        for row in rows:
            record = dict(row)
            latest.setdefault(record["path"], record)
        return list(latest.values())

    def all_artifacts(self) -> list[dict]:
        """出：全部登记产物（不限轮次），每个路径只取**最近一次**登记。

        与 :meth:`artifacts_by_round` 同一套去重口径。消费方是会话窗口的越轨扫描
        （#31 补）：会话里改**旧轮**登记产物同样是越轨，而 emit 守卫与冻结门都按
        当前轮圈定——全量只有这里查。轮次键 ``round_no`` 可为空（不限轮的产物），
        一并纳入。
        """
        rows = self._conn.execute(
            "SELECT * FROM artifacts WHERE run_id = ? ORDER BY artifact_id DESC",
            (self.run_id,),
        ).fetchall()
        latest: dict[str, dict] = {}
        for row in rows:
            record = dict(row)
            latest.setdefault(record["path"], record)
        return list(latest.values())

    # ------------------------------------------------------------ effective state
    def record_effective_state(self, state: dict) -> None:
        """入：``state`` 生效态字典（``EffectiveState.to_dict()`` 的产物，含
        state_id / round_no / action / source / service / binary / measurement /
        evidence 四组指纹）。出：无（同 state_id 覆盖）。
        """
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
        """入：无。出：最近一条生效态记录（四组指纹已从 JSON 反序列化为字典/列表），
        无记录返回 None（表示尚未 keep 过，生效态即基线）。
        """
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
        """入：``approval_id`` 审批标识、``kind`` 审批类型（CANN_CLONE /
        GLOBAL_INSTALL）、``payload`` 决策所需信息（如仓库体积、影响范围）。
        出：无（写入待决审批）。
        """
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
        """入：``approval_id``、``decision`` 决定（approved / denied / timeout）、
        ``by`` 决定者（user / reconciler）。出：无。
        """
        self._conn.execute(
            "UPDATE approvals SET decided_at = ?, decision = ?, decided_by = ?"
            " WHERE approval_id = ? AND run_id = ?",
            (_now(), decision, by, approval_id, self.run_id),
        )

    def pending_approvals(self) -> list[dict]:
        """入：无。出：尚未决定的审批列表，按请求时间排列。"""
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
        """追加事件——同时写 SQLite（可索引）与 jsonl（可移交/可 follow）。

        入：``event_type`` 事件类型（phase_decision / task_done / reconcile /
        policy_denied…）、``payload`` 事件内容（阶段迁移事件须含
        ``predicate_inputs``，这是可重放的来源）、``phase`` 与 ``round_no``
        发生位置。出：该事件的自增序号（供 ``--follow`` 做游标）。
        """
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
        """入：``since_seq`` 只取序号大于它的事件（follow 游标）、``event_type``
        按类型过滤、``limit`` 条数上限。出：事件列表，``payload`` 已反序列化为字典。
        """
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
