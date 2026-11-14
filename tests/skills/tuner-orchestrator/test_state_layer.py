"""状态层测试：SQLite 控制态、产物索引、生效态对账、Reconciler。

覆盖 `state/store.py`（控制态与事件）、`state/artifacts.py`（原子写与哈希登记）、
`state/effective.py`（生效态指纹与三值对账）、`state/reconcile.py`（每 tick 的
残留清理）。

关注点集中在中断恢复的正确性：恢复时读回的控制态是否完整、磁盘产物是否未被外部
改动、实际环境与记录的生效态是否一致、上次异常退出留下的残留能否被清理。
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from msagent.tuner_orchestrator.state.artifacts import (
    ArtifactStore,
    atomic_write_json,
    sha256_of,
)
from msagent.tuner_orchestrator.state.effective import (
    EffectiveState,
    compare,
    fingerprint_dict,
)
from msagent.tuner_orchestrator.state import migration
from msagent.tuner_orchestrator.state.reconcile import Reconciler
from msagent.tuner_orchestrator.state.store import SCHEMA_VERSION, StateStore


@pytest.fixture
def store(tmp_path: Path):
    """提供一个已建 run 记录的临时 StateStore。

    出：绑定到临时 run 目录的 :class:`StateStore`，已写入 model、intent 与预算，
    用例可直接操作阶段、任务与事件。用例结束后关闭连接。
    """
    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir()
    # S3f：预走迁移链（on_event=None＝fixture 面，落戳不落事件）——本套件钉
    # 事件机制本身，开库零事件保持原语义；「无戳首开走链」另钉专例。
    migration.migrate_run_dir(run_dir)
    instance = StateStore(run_dir, "tuner-demo")
    instance.create_run(model="demo", intent={"mode": "full_loop"}, budget_minutes=480)
    yield instance
    instance.close()


# ---------------------------------------------------------------- StateStore


def test_create_and_read_run(store):
    """建 run 后可读回全部登记信息，初始阶段为 INIT，意图以 JSON 原样保存。"""
    run = store.get_run()
    assert run is not None
    assert run["model"] == "demo"
    assert run["current_phase"] == "INIT"
    assert json.loads(run["intent_json"])["mode"] == "full_loop"


def test_relative_run_dir_is_resolved_to_absolute(tmp_path, monkeypatch):
    """相对路径起 run（真机 CWD 相对形态）→ run_dir 绝对化：库、事件与下游
    推算（如 effective_projection_params 的五参路径）自此一律拿绝对路径，
    与 coordinator/freeze 的 run_dir resolve 口径对齐（结构口刀的观察项收口，
    捎带小刀）。"""
    monkeypatch.chdir(tmp_path)
    instance = StateStore(Path("tuner-demo"), "tuner-demo")
    try:
        assert instance.run_dir.is_absolute()
        assert instance.run_dir == (tmp_path / "tuner-demo").resolve()
    finally:
        instance.close()


def test_phase_lifecycle(store):
    """进入与退出阶段各留一条历史记录，退出原因随之落库，run 的当前阶段同步更新。"""
    store.enter_phase("PREFLIGHT", 1)
    store.exit_phase("PREFLIGHT", "env_ready")
    history = store.phase_history()
    assert len(history) == 1
    assert history[0]["exit_reason"] == "env_ready"
    assert store.get_run()["current_phase"] == "PREFLIGHT"


def test_task_lifecycle_and_idempotency(store):
    """任务入库后默认排队，状态可更新；按幂等键可检索到已成功的任务，
    未登记的键返回 None。"""
    store.insert_task(
        {
            "task_id": "t1",
            "kind": "env.resolve",
            "phase": "PREFLIGHT",
            "idempotency_key": "k1",
            "params": {"config": "e2e.yaml"},
        }
    )
    assert store.get_task("t1")["state"] == "queued"
    store.update_task("t1", state="succeeded", exit_code=0, finished_at="now")
    # 幂等：同 key 的已成功任务可复用，不重复执行
    assert store.find_task_by_idempotency("k1")["task_id"] == "t1"
    assert store.find_task_by_idempotency("other") is None


def test_idempotency_only_matches_succeeded(store):
    """失败的任务不算可复用结果——否则故障会被永久缓存。"""
    store.insert_task({"task_id": "t2", "kind": "x", "idempotency_key": "k2"})
    store.update_task("t2", state="failed")
    assert store.find_task_by_idempotency("k2") is None


def test_events_are_appended_to_both_sqlite_and_jsonl(store):
    """事件双写：SQLite 可索引，jsonl 可移交与 follow。"""
    seq = store.append_event(
        "phase_decision", {"from": "INIT", "to": "PREFLIGHT"}, phase="INIT", round_no=1
    )
    assert seq > 0
    rows = store.events()
    assert len(rows) == 1
    assert rows[0]["payload"]["to"] == "PREFLIGHT"

    lines = store.events_path.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 1
    assert json.loads(lines[0])["type"] == "phase_decision"


def test_events_filter_and_cursor(store):
    """事件支持按类型过滤与按序号游标增量读取，后者是 `tuner watch` 续读的基础。"""
    for i in range(5):
        store.append_event("task_done" if i % 2 else "phase_decision", {"i": i})
    assert len(store.events(event_type="task_done")) == 2
    first = store.events(limit=1)[0]
    assert len(store.events(since_seq=first["seq"])) == 4


def test_fresh_open_walks_migration_chain_once(tmp_path):
    """无戳 run 目录首开走链——链上每道迁移各落一笔 ``run_format_migrated``
    （空盘＝只落戳不搬件），戳落盘；重开零动作（家法 ① 幂等：已到位的 run
    重开 N 次零写副作用）。store fixture 预走链规避此路径，此处是它的正面
    钉。事件笔数随链走（链长＝迁移数）、末笔 to_version 落 FORMAT_VERSION。"""
    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir()
    first = StateStore(run_dir, "tuner-demo")
    rows = first.events()
    assert [r["type"] for r in rows] == [migration.MIGRATION_EVENT] * len(
        migration.MIGRATIONS
    )
    payload = rows[0]["payload"]
    assert payload["from_version"] == 0
    assert payload["to_version"] == 1
    assert payload["name"] == migration.MIGRATIONS[0].name
    assert payload["moved"] is None  # 空盘：搬件面无事发生，只落戳记账
    second_migration = rows[1]["payload"]  # 第二道：phase.json 补双层键
    assert second_migration["from_version"] == 1
    assert second_migration["to_version"] == 2
    assert second_migration["name"] == "phase-dual-layer"
    assert second_migration["phase_json"] is False  # 空盘：phase.json 无事可补
    third_migration = rows[2]["payload"]  # 第三道：phase.json 换词
    assert third_migration["from_version"] == 2
    assert third_migration["to_version"] == migration.FORMAT_VERSION
    assert third_migration["name"] == "phase-word-rekey"
    assert third_migration["phase_json"] is False
    assert (run_dir / "state" / "format_version.json").is_file()
    first.close()

    second = StateStore(run_dir, "tuner-demo")
    assert second.events() == rows  # 重开不再走链、不落新笔
    assert second.format_version == migration.FORMAT_VERSION
    second.close()


def test_approval_flow(store):
    """审批请求登记后进入待决列表，裁决后移出——待决列表为空是副作用放行的前提。"""
    store.request_approval("a1", "CANN_CLONE", {"repo_size_gb": 12})
    assert len(store.pending_approvals()) == 1
    store.decide_approval("a1", "approved")
    assert store.pending_approvals() == []


def test_effective_state_roundtrip_via_store(store):
    """生效态经库存取后内容不变，且 `latest_effective_state` 返回最近一条——
    对账以它为基准。"""
    state = EffectiveState.build(1, commit="abc", bench_lock={"seed": 0})
    store.record_effective_state(state.to_dict())
    latest = store.latest_effective_state()
    assert latest["source"]["commit"] == "abc"
    assert latest["round_no"] == 1


def test_schema_version_mismatch_refuses_resume(tmp_path):
    """跨版本恢复直接拒绝——语义可能已变，静默继续比报错危险。"""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    store = StateStore(run_dir, "r1")
    store._conn.execute("UPDATE schema_version SET version = ?", (SCHEMA_VERSION + 99,))
    store.close()
    with pytest.raises(RuntimeError, match="schema 版本不匹配"):
        StateStore(run_dir, "r1")


# ---------------------------------------------------------------- ArtifactStore


def test_atomic_write_leaves_no_temp_file(tmp_path):
    """原子写须自动建父目录、写出完整内容且不残留临时文件。

    这是 P0 缺陷②（进程被中断留下半截 JSON，后续判定读到残缺数据）的源头治理。
    """
    target = tmp_path / "sub" / "a.json"
    atomic_write_json(target, {"x": 1})
    assert json.loads(target.read_text(encoding="utf-8")) == {"x": 1}
    assert list(tmp_path.glob("**/*.tmp")) == []


def test_artifact_register_and_verify(store):
    """写入产物时登记哈希与大小；内容未变则校验一致，被外部改动后校验失败。

    恢复时据此拦住"产物已变但控制态仍按原值判定"的情形。
    """
    artifacts = ArtifactStore(store.run_dir, store)
    info = artifacts.write_json("round-1/round-1.json", {"round": 1})
    assert info["sha256"] and info["size_bytes"] > 0

    ok, note = artifacts.verify("round-1/round-1.json")
    assert ok is True and note == "一致"

    # 外部篡改 → 校验失败（恢复时据此拦住）
    (store.run_dir / "round-1" / "round-1.json").write_text(
        '{"round": 2}', encoding="utf-8"
    )
    ok, note = artifacts.verify("round-1/round-1.json")
    assert ok is False and "已被改动" in note


def test_artifact_verify_missing_file(store):
    """已登记但文件不存在时校验失败并说明缺失，不得当作一致放过。"""
    artifacts = ArtifactStore(store.run_dir, store)
    ok, note = artifacts.verify("nope.json")
    assert ok is False and "缺失" in note


def test_artifact_verify_unregistered_is_tolerated(tmp_path):
    """未登记的产物视为一致——无基准可比，不能因此拦住流程。"""
    artifacts = ArtifactStore(tmp_path)
    (tmp_path / "x.json").write_text("{}", encoding="utf-8")
    ok, _ = artifacts.verify("x.json")
    assert ok is True


def test_append_text_reregisters_hash(store):
    """追加写（如重部署日志）后须重新登记哈希，否则下次校验会把正常追加判为被篡改。"""
    artifacts = ArtifactStore(store.run_dir, store)
    artifacts.append_text("round-1/redeploy.log", "line1\n")
    first = store.get_artifact("round-1/redeploy.log")["sha256"]
    artifacts.append_text("round-1/redeploy.log", "line2\n")
    second = store.get_artifact("round-1/redeploy.log")["sha256"]
    assert first != second, "追加写后须重新登记 hash"


def test_sha256_of_matches_hashlib(tmp_path):
    """分块读取的哈希实现须与 hashlib 直接计算结果一致（产物可能达 GB 级，不能整体读入）。"""
    import hashlib

    path = tmp_path / "f.bin"
    path.write_bytes(b"hello")
    assert sha256_of(path) == hashlib.sha256(b"hello").hexdigest()


# ------------------------------------------------- 留底与恢复（#31 四件套之一）


def test_register_keeps_backup_and_restore_roundtrip(store):
    """登记即留底：小件产物登记时留内容副本；越轨改动后可从副本恢复登记版。

    真机 #31 的根子：只算 sha 不留底，"同一性"检出了也无从恢复，人工只剩
    "转正改动"一条路。
    """
    artifacts = ArtifactStore(store.run_dir, store)
    info = artifacts.write_json("round-1/tuning/comparison.md", {"v": 1})
    backup = store.run_dir / "state/artifact-backup/round-1/tuning/comparison.md"
    assert backup.is_file()
    assert sha256_of(backup) == info["sha256"]

    # 越轨改动 → 恢复 → 校验回到一致
    (store.run_dir / "round-1/tuning/comparison.md").write_text(
        "## 收口补充记录", encoding="utf-8"
    )
    ok, _ = artifacts.verify("round-1/tuning/comparison.md")
    assert ok is False
    assert artifacts.restore("round-1/tuning/comparison.md") == ""
    ok, note = artifacts.verify("round-1/tuning/comparison.md")
    assert ok is True and note == "一致"


def test_restore_without_backup_reports_reason(store):
    """无副本（存量 run、留底失败）时恢复报原因，不抛、不假装成功。"""
    artifacts = ArtifactStore(store.run_dir, store)
    artifacts.write_text("round-1/x.txt", "hello")
    (store.run_dir / "state/artifact-backup/round-1/x.txt").unlink()
    error = artifacts.restore("round-1/x.txt")
    assert error == "无登记副本"


def test_quarantine_keeps_dirty_content_before_restore(store):
    """隔离留证：恢复登记版之前，改动版抄进 artifact-quarantine（越轨不等于无价值）。"""
    artifacts = ArtifactStore(store.run_dir, store)
    artifacts.write_text("round-1/note.md", "original")
    target = store.run_dir / "round-1/note.md"
    target.write_text("original + 勘误", encoding="utf-8")

    rel = artifacts.quarantine("round-1/note.md", tag="abc123def456")
    assert rel == "state/artifact-quarantine/round-1/note.md.abc123def456"
    assert (store.run_dir / rel).read_text(encoding="utf-8") == "original + 勘误"

    # 产物不存在时如实返回空串——没有内容可隔离，不造空档
    assert artifacts.quarantine("round-1/gone.md", tag="x") == ""


def test_backup_refreshes_on_reregister(store):
    """重登记刷新副本：追加写（如 redeploy.log）后副本须跟到新内容，否则恢复
    会把正常演进回退成旧账。"""
    artifacts = ArtifactStore(store.run_dir, store)
    artifacts.append_text("round-1/redeploy.log", "line1\n")
    artifacts.append_text("round-1/redeploy.log", "line2\n")
    backup = store.run_dir / "state/artifact-backup/round-1/redeploy.log"
    assert backup.read_text(encoding="utf-8") == "line1\nline2\n"
    ok, _ = artifacts.verify("round-1/redeploy.log")
    assert ok is True


def test_backup_skips_oversized(monkeypatch, store):
    """超限大件不留副本（与校验跳过的是同一批）——给 GB 级采集件留副本不可接受。"""
    from msagent.tuner_orchestrator.state import artifacts as mod

    monkeypatch.setattr(mod, "MAX_BACKUP_BYTES", 8)
    artifacts = ArtifactStore(store.run_dir, store)
    artifacts.write_text("round-1/big.csv", "x" * 16)
    assert not (
        store.run_dir / "state/artifact-backup/round-1/big.csv"
    ).is_file()
    # 登记与校验不受影响：锚照记，只是退化为只检不恢
    ok, _ = artifacts.verify("round-1/big.csv")
    assert ok is True


# ---------------------------------------------------------------- EffectiveState


def test_fingerprint_is_key_order_independent():
    """口径指纹对键顺序不敏感——否则同一口径会算出不同指纹。"""
    assert fingerprint_dict({"a": 1, "b": 2}) == fingerprint_dict({"b": 2, "a": 1})


def test_effective_state_write_and_read(tmp_path):
    """生效态落盘后可完整读回。该文件是跨进程的事实来源：恢复时的新进程据此
    判断实际环境是否仍与上次保留的状态相符。"""
    state = EffectiveState.build(2, commit="c2", port=8000, bench_lock={"seed": 0})
    state.write(tmp_path)
    restored = EffectiveState.read(tmp_path)
    assert restored is not None
    assert restored.round_no == 2
    assert restored.source["commit"] == "c2"


def test_compare_no_record_is_consistent():
    """首轮尚无 keep：基线态本身就是起点。"""
    verdict = compare(None, {"commit": "anything"})
    assert verdict.is_consistent


def test_compare_all_match():
    """四组指纹（代码、二进制、服务、度量口径）全部相符时判为一致，可直接继续。"""
    state = EffectiveState.build(
        1,
        commit="c1",
        diff_sha256="d1",
        service_pid=100,
        port=8000,
        bench_lock={"seed": 0},
    )
    actual = {
        "commit": "c1",
        "diff_sha256": "d1",
        "service_pid": 100,
        "port": 8000,
        "bench_lock_sha256": state.measurement["bench_lock_sha256"],
        "binary": [],
    }
    assert compare(state, actual).is_consistent


def test_compare_half_applied_patch_is_undecidable():
    """最危险的情形：patch 装了一半 → 必须停，不得在度量前继续。"""
    state = EffectiveState.build(1, commit="c1")
    verdict = compare(state, {"commit": "c1", "patch_half_applied": True})
    assert verdict.needs_block
    assert verdict.status == "undecidable"


def test_compare_service_only_mismatch_is_rebuildable():
    """仅服务进程号不符（服务被重启或抢占）判为可重建，处置方式是重启服务，
    不必推翻已有结论。"""
    state = EffectiveState.build(
        1, commit="c1", service_pid=100, port=8000, bench_lock={"seed": 0}
    )
    actual = {
        "commit": "c1",
        "service_pid": 999,
        "port": 8000,
        "bench_lock_sha256": state.measurement["bench_lock_sha256"],
        "binary": [],
    }
    verdict = compare(state, actual)
    assert verdict.status == "rebuildable"
    assert "重启服务" in verdict.detail


def test_compare_code_mismatch_needs_redeploy():
    """代码提交不符判为可重建，处置方式是恢复到记录的代码态后重新部署。"""
    state = EffectiveState.build(1, commit="c1", bench_lock={"seed": 0})
    actual = {
        "commit": "OTHER",
        "bench_lock_sha256": state.measurement["bench_lock_sha256"],
        "binary": [],
    }
    verdict = compare(state, actual)
    assert verdict.status == "rebuildable"
    assert "恢复代码" in verdict.detail


def test_compare_binary_mismatch_detected():
    """二进制产物哈希变化须被识别并在不符项中指明具体文件。

    源码一致而编译产物不同（如残留旧 .so 未被替换）时，度量结果对应的其实是
    另一份实现。
    """
    state = EffectiveState.build(
        1, commit="c1", binaries=[{"path": "a.so", "sha256": "x"}], bench_lock={}
    )
    actual = {
        "commit": "c1",
        "binary": [{"path": "a.so", "sha256": "y"}],
        "bench_lock_sha256": state.measurement["bench_lock_sha256"],
    }
    verdict = compare(state, actual)
    assert any("a.so" in m for m in verdict.mismatches)


def test_compare_bench_lock_mismatch_detected():
    """度量口径指纹变化须被识别：口径一旦改变，新旧轮次的数字不再可比。"""
    state = EffectiveState.build(1, commit="c1", bench_lock={"seed": 0})
    actual = {"commit": "c1", "bench_lock_sha256": "different", "binary": []}
    verdict = compare(state, actual)
    assert any("bench_lock" in m for m in verdict.mismatches)


# ---------------------------------------------------------------- Reconciler


def test_reconciler_fails_dead_tasks(store):
    """进程已死但 state=running 的任务 → 判失败并记录。"""
    store.insert_task({"task_id": "t1", "kind": "x"})
    store.update_task("t1", state="running", lease_id="pid:999999")
    report = Reconciler(store.run_dir, store).run()
    assert "t1" in report.failed_tasks
    assert store.get_task("t1")["state"] == "failed"
    assert store.get_task("t1")["error_class"] == "dead_holder"


def test_reconciler_reaps_stale_lease_handle_row_by_age(store):
    """lease-XXXX 句柄形行按寿命判死（第三形态，005059 实锤）：进程内租约
    随协调器死亡蒸发、DB 行成幽灵——600s TTL 兜底收尸（无 started_at 按
    TTL 已满处理）。"""
    store.insert_task({"task_id": "t2", "kind": "x"})
    store.update_task("t2", state="running", lease_id="lease-abc")
    Reconciler(store.run_dir, store).run()
    assert store.get_task("t2")["state"] == "failed"
    assert store.get_task("t2")["error_class"] == "dead_holder"


def test_reconciler_expires_stale_approvals(store):
    """超期未裁决的审批请求自动过期并移出待决列表，避免 run 无限期停等人工响应。"""
    old = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    store.request_approval("a1", "CANN_CLONE", {})
    store._conn.execute(
        "UPDATE approvals SET requested_at = ? WHERE approval_id = 'a1'", (old,)
    )
    report = Reconciler(store.run_dir, store).run()
    assert "a1" in report.expired_approvals
    assert store.pending_approvals() == []


def test_reconciler_keeps_fresh_approvals(store):
    """未超期的审批请求保持待决，不得被清理——否则人工尚未裁决即被当作超时处理。"""
    store.request_approval("a2", "GLOBAL_INSTALL", {})
    report = Reconciler(store.run_dir, store).run()
    assert report.expired_approvals == []
    assert len(store.pending_approvals()) == 1


def test_reconciler_reaps_only_own_pid_file(store):
    """只扫本 run 的 serve.pid——禁止按 argv 扫杀（会杀死 agent 自身）。"""
    pid_file = store.run_dir / "baseline" / "serve.pid"
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    pid_file.write_text("999999", encoding="utf-8")
    report = Reconciler(store.run_dir, store).run()
    assert 999999 in report.reaped_servers
    assert not pid_file.exists(), "死进程的 PID 文件应清理，避免误判服务仍在"


def test_reconciler_rule_failure_does_not_stop_others(store, monkeypatch):
    """单条规则抛异常只记入 failures，其余规则照常执行。"""
    reconciler = Reconciler(store.run_dir, store)

    def _boom(report):
        raise RuntimeError("人为故障")

    monkeypatch.setattr(reconciler, "_fail_dead_tasks", _boom)
    store.request_approval("a3", "X", {})
    store._conn.execute(
        "UPDATE approvals SET requested_at = ? WHERE approval_id = 'a3'",
        ((datetime.now(timezone.utc) - timedelta(hours=2)).isoformat(),),
    )
    report = reconciler.run()
    assert any("人为故障" in f for f in report.failures)
    assert "a3" in report.expired_approvals, "其余规则应照常执行"


def test_reconciler_emits_event_only_when_acted(store):
    """无残留可清理时不写事件；确有处置时才写一条。

    Reconciler 每 tick 都会运行，若无条件记事件，事件流会被空转记录淹没。
    """
    before = len(store.events())
    Reconciler(store.run_dir, store).run()  # 无事可做
    assert len(store.events()) == before

    store.insert_task({"task_id": "t9", "kind": "x"})
    store.update_task("t9", state="running", lease_id="pid:999999")
    Reconciler(store.run_dir, store).run()
    assert len(store.events()) == before + 1


# ------------------------------------------------- 跨平台 PID 检测（Linux 为主）


def test_pid_alive_rejects_nonpositive():
    """非正数进程号一律判为不存在：0 与负数在 POSIX 下对 kill 有特殊含义
    （0 表示本进程组、负数表示指定进程组），不能透传给系统调用。"""
    from msagent.tuner_orchestrator.state.reconcile import _pid_alive

    assert _pid_alive(0) is False
    assert _pid_alive(-1) is False


def test_pid_alive_detects_self_and_missing():
    """当前进程存活、极大 PID 不存在——两个平台都应如此。"""
    import os

    from msagent.tuner_orchestrator.state.reconcile import _pid_alive

    assert _pid_alive(os.getpid()) is True
    assert _pid_alive(999999) is False


@pytest.mark.skipif(
    not Path("/proc").is_dir(), reason="需要 Linux 的 /proc（目标主平台）"
)
def test_procfs_treats_zombie_as_dead():
    """Linux 主路径的增量价值：僵尸进程判死，而信号探测会误判为存活。

    服务崩溃后父进程未 wait 时会留下 Z 状态表项——若按存活处理，孤儿回收会
    永远跳过它，服务端口与显存都拿不回来。
    """
    import os
    import time

    from msagent.tuner_orchestrator.state.reconcile import _pid_alive, _pid_alive_posix

    pid = os.fork()
    if pid == 0:
        os._exit(0)
    try:
        time.sleep(0.3)
        assert _pid_alive(pid) is False, "/proc 路径应把僵尸判为已死"
        assert _pid_alive_posix(pid) is True, (
            "信号探测会误判存活——这正是走 /proc 的理由"
        )
    finally:
        os.waitpid(pid, 0)
    assert _pid_alive(pid) is False


@pytest.mark.skipif(not Path("/proc").is_dir(), reason="需要 Linux 的 /proc")
def test_procfs_parses_comm_with_spaces_and_parens():
    """/proc/<pid>/stat 的 comm 字段可能含空格与括号，须从末个 ')' 右侧切分。"""
    from msagent.tuner_orchestrator.state.reconcile import _pid_alive_procfs

    import os

    assert _pid_alive_procfs(os.getpid()) is True
    assert _pid_alive_procfs(999999) is False


def test_disk_sampling_is_cross_platform(store):
    """磁盘采样用 shutil.disk_usage——Linux 与 Windows 均可用（原 os.statvfs 仅 POSIX）。"""
    from msagent.tuner_orchestrator.state.reconcile import Reconciler

    report = Reconciler(store.run_dir, store, enable_health_sampling=True).run()
    # 正常环境不应触发告警，更不应因平台差异进 failures
    assert not any("statvfs" in f for f in report.failures)
    assert report.failures == []


# ------------------------------------------------- 交接回传产物的字段校验


def _tuning_payload(**overrides):
    """出：一份合规的 ``tuning_result.json`` 内容（可按需覆盖字段）。"""
    payload = {
        "round": 3,
        "op": "demo_op",
        "converged": True,
        "build_failed": False,
        "precision_pass": True,
        "declared_negative": False,
        "op_speedup_pct": 8.5,
        "gain_threshold_pct": 0.0,
        "critic_verdict": "approve",
        "comparison": "round-3/tuning/demo_op/comparison.md",
    }
    payload.update(overrides)
    return payload


def _redeploy_payload(**overrides):
    """出：一份合规的 ``redeploy_result.json`` 内容（可按需覆盖字段）。"""
    payload = {
        "round": 3,
        "applied": True,
        "effective_verified": True,
        "source": "vllm-ascend",
        "rollback_path": "git checkout -- ops/triton/bincount.py",
        "commit": "c1",
        "verification": {
            "binary_mtime_ok": True,
            "maps_path_ok": True,
            "no_jit_fallback": True,
        },
    }
    payload.update(overrides)
    return payload


def test_tuning_result_accepts_complete_payload():
    """字段齐备的调优结论通过校验，不产生错误。"""
    from msagent.tuner_orchestrator.state import schema

    errors, _ = schema.validate_tuning_result(
        _tuning_payload(), path="round-3/tuning/tuning_result.json", round_no=3
    )
    assert errors == []


def test_tuning_result_requires_explicit_critic_verdict():
    """合入结论必须显式给出，不得由控制面默认为通过。"""
    from msagent.tuner_orchestrator.state import schema

    payload = _tuning_payload()
    payload.pop("critic_verdict")
    errors, _ = schema.validate_tuning_result(
        payload, path="round-3/tuning/tuning_result.json", round_no=3
    )
    assert any(e.field == "critic_verdict" for e in errors)


def test_tuning_result_rejects_approve_without_precision():
    """精度未通过却给 approve 判非法——结论门禁要求前后 precision=pass。"""
    from msagent.tuner_orchestrator.state import schema

    errors, _ = schema.validate_tuning_result(
        _tuning_payload(precision_pass=False, critic_verdict="approve"),
        path="round-3/tuning/tuning_result.json",
        round_no=3,
    )
    assert any(e.field == "critic_verdict" for e in errors)


def test_tuning_result_skips_gain_checks_when_build_failed():
    """编译失败时不再追究收益与精度取值的合理性——此时无收益可言。"""
    from msagent.tuner_orchestrator.state import schema

    errors, _ = schema.validate_tuning_result(
        _tuning_payload(
            build_failed=True, precision_pass=False, critic_verdict="approve"
        ),
        path="round-3/tuning/tuning_result.json",
        round_no=3,
    )
    assert errors == []


def test_tuning_result_requires_declared_negative_field():
    """负结果申报字段必填（11-06 分家刀）：缺失的报错须带教学——何时写
    true、其余一律 false。会话（含旧形态产物）撞缺失错误即可从文案推出
    完整改法，自纠不靠猜。"""
    from msagent.tuner_orchestrator.state import schema

    payload = _tuning_payload()
    payload.pop("declared_negative")
    errors, _ = schema.validate_tuning_result(
        payload, path="round-3/tuning/tuning_result.json", round_no=3
    )
    named = [e for e in errors if e.field == "declared_negative"]
    assert named and "机制清单收口" in str(named[0])


def test_tuning_result_rejects_declaring_negative_while_still_iterating():
    """相干性钉（分家刀）：申报负结果是终局动作，与「仍在迭代」
    （converged=false）互斥——「还在干活却申报终局」当场拒收，报错给出
    两字段各归其位的改法。"""
    from msagent.tuner_orchestrator.state import schema

    errors, _ = schema.validate_tuning_result(
        _tuning_payload(converged=False, declared_negative=True),
        path="round-3/tuning/tuning_result.json",
        round_no=3,
    )
    named = [e for e in errors if e.field == "declared_negative"]
    assert named and "互斥" in str(named[0])


def test_tuning_result_accepts_both_split_forms():
    """分家后的两张合法形态：中间态（converged=false＋不申报——控制面
    继续等）与负结果终稿（converged=true＋declared_negative=true——⑥e
    据以判弃）。"""
    from msagent.tuner_orchestrator.state import schema

    for payload in (
        _tuning_payload(
            converged=False, declared_negative=False, critic_verdict="redirect"
        ),
        _tuning_payload(converged=True, declared_negative=True, op_speedup_pct=-0.034),
    ):
        errors, _ = schema.validate_tuning_result(
            payload, path="round-3/tuning/tuning_result.json", round_no=3
        )
        assert errors == []


def test_handoff_result_round_must_match_directory():
    """轮号与所在目录不一致判非法：产物会被当作另一轮的事实消费，而目录名与内容
    不符这件事本身不会报错。
    """
    from msagent.tuner_orchestrator.state import schema

    errors, _ = schema.validate_tuning_result(
        _tuning_payload(round=2), path="round-3/tuning/tuning_result.json", round_no=3
    )
    assert any(e.field == "round" for e in errors)


def test_tuning_result_rejects_legacy_field_names():
    """真机首轮的同类错误：``op`` 写成 ``name``、``round`` 写成 ``round_no``。

    两者都报出来，使 AI 会话一次就能看全要改哪几个字段，而非改一个再撞一次。
    """
    from msagent.tuner_orchestrator.state import schema

    payload = _tuning_payload()
    payload["name"] = payload.pop("op")
    payload["round_no"] = payload.pop("round")
    errors, _ = schema.validate_tuning_result(
        payload, path="round-3/tuning/tuning_result.json", round_no=3
    )
    fields = {e.field for e in errors}
    assert {"op", "round"} <= fields


def test_tuning_result_names_the_nested_grouping_form():
    """真机 1.95 attempt 1：算子名写 operator.name、精度写 precision.final_state。

    平铺键缺失的报错只说「缺失」，AI 会话无从推出「要平铺」这个改法——检测到
    分组键时须把形态要求说破，自纠才不靠猜。
    """
    from msagent.tuner_orchestrator.state import schema

    payload = _tuning_payload()
    payload["operator"] = {"name": payload.pop("op")}
    payload["precision"] = {"final_state": "pass"}
    payload.pop("precision_pass")
    errors, _ = schema.validate_tuning_result(
        payload, path="round-3/tuning/tuning_result.json", round_no=3
    )
    messages = " ".join(e.message for e in errors)
    assert "顶层平铺" in messages
    fields = {e.field for e in errors}
    assert {"op", "precision_pass"} <= fields


def test_redeploy_result_accepts_complete_payload():
    """字段齐备的回灌结论通过校验。"""
    from msagent.tuner_orchestrator.state import schema

    errors, _ = schema.validate_redeploy_result(
        _redeploy_payload(), path="round-3/redeploy_result.json", round_no=3
    )
    assert errors == []


def test_redeploy_result_rejects_self_asserted_verification():
    """自述生效通过而三层确认未全过判非法——只给总结论无从审计。"""
    from msagent.tuner_orchestrator.state import schema

    errors, _ = schema.validate_redeploy_result(
        _redeploy_payload(
            verification={
                "binary_mtime_ok": True,
                "maps_path_ok": False,
                "no_jit_fallback": True,
            }
        ),
        path="round-3/redeploy_result.json",
        round_no=3,
    )
    assert any(e.field == "effective_verified" for e in errors)


def test_redeploy_result_python_layer_dispatch_skips_inapplicable_maps():
    """口一（27B r002 redeploy-0025 实锤、17 裁 c1）：python_layer 的合成键集
    分派为两键（binary 进程新起＋冒烟无回退）——maps 层对纯 .py 结构性测不到
    （不经 mmap）、载荷照记 False，effective_verified=true 不再被三键合取拒掉。
    分派依据＝产物内 ``redeploy_class`` 字段（执行器写侧落的同一个键），
    写读同判据、单源在类别字段；手写产物缺该键保守退回三键（上一条用例钉）。"""
    from msagent.tuner_orchestrator.state import schema

    errors, _ = schema.validate_redeploy_result(
        _redeploy_payload(
            redeploy_class="python_layer",
            verification={
                "binary_mtime_ok": True,
                "maps_path_ok": False,
                "no_jit_fallback": True,
            },
        ),
        path="round-3/redeploy_result.json",
        round_no=3,
    )
    assert errors == []


def test_redeploy_result_python_layer_dispatch_still_requires_both_keys():
    """分派不是放水：python_layer 的两键缺一不可——binary False 时
    effective_verified=true 照样拒（合取发生在分派键集上，只是键集换了）。"""
    from msagent.tuner_orchestrator.state import schema

    errors, _ = schema.validate_redeploy_result(
        _redeploy_payload(
            redeploy_class="python_layer",
            verification={
                "binary_mtime_ok": False,
                "maps_path_ok": False,
                "no_jit_fallback": True,
            },
        ),
        path="round-3/redeploy_result.json",
        round_no=3,
    )
    assert any(e.field == "effective_verified" for e in errors)


def test_redeploy_result_verify_form_dispatches_for_triton_python_carrier():
    """11-05 形态/类别解耦刀（真机 1.95 round-4 REDEPLOY 熔断）：.py 载体的
    triton kernel 与 python_layer 同属 python 形态——``verify_form`` 给出即按
    形态分派合成键集，maps 层照记 False 但不参与合取；类别字段是 triton_kernel
    也不拦（形态字段优先，写读同判据、单源移到形态字段）。"""
    from msagent.tuner_orchestrator.state import schema

    errors, _ = schema.validate_redeploy_result(
        _redeploy_payload(
            redeploy_class="triton_kernel",
            verify_form="python_layer",
            verification={
                "binary_mtime_ok": True,
                "maps_path_ok": False,
                "no_jit_fallback": True,
            },
        ),
        path="round-3/redeploy_result.json",
        round_no=3,
    )
    assert errors == []


def test_redeploy_result_verify_form_dispatches_for_csrc_python_carrier():
    """csrc 类别×python 形态（真机 1.95 round-3 ConcatD 实锤、11-08 刀）：
    ``verify_form=python_layer`` 给出即按形态分派合成键集——maps 照记 False
    不参与合取，类别字段是 vllm_ascend_csrc 也不拦（形态优先，写读同判据、
    单源在形态字段）。"""
    from msagent.tuner_orchestrator.state import schema

    errors, _ = schema.validate_redeploy_result(
        _redeploy_payload(
            redeploy_class="vllm_ascend_csrc",
            verify_form="python_layer",
            verification={
                "binary_mtime_ok": True,
                "maps_path_ok": False,
                "no_jit_fallback": True,
            },
        ),
        path="round-3/redeploy_result.json",
        round_no=3,
    )
    assert errors == []


def test_redeploy_result_compiled_form_overrides_python_layer_class():
    """形态优先于类别：``verify_form=compiled`` 时即便 ``redeploy_class`` 是
    python_layer 也按三键合取——maps=False 的产物被拒（该形态下有编译载体、
    maps 是有效证据层，两键过门不能再自称生效）。"""
    from msagent.tuner_orchestrator.state import schema

    errors, _ = schema.validate_redeploy_result(
        _redeploy_payload(
            redeploy_class="python_layer",
            verify_form="compiled",
            verification={
                "binary_mtime_ok": True,
                "maps_path_ok": False,
                "no_jit_fallback": True,
            },
        ),
        path="round-3/redeploy_result.json",
        round_no=3,
    )
    assert any(e.field == "effective_verified" for e in errors)


def test_redeploy_result_rejects_verify_form_outside_vocab():
    """``verify_form`` 是封闭词表（python_layer/compiled）：写错值当场报字段
    错，而不是静默按缺省分派——拼错的形态字段会把 maps 面悄悄摘掉或放水。"""
    from msagent.tuner_orchestrator.state import schema

    errors, _ = schema.validate_redeploy_result(
        _redeploy_payload(verify_form="python-layr"),
        path="round-3/redeploy_result.json",
        round_no=3,
    )
    assert any(e.field == "verify_form" for e in errors)


def test_redeploy_result_requires_rollback_path():
    """回退路径必填：回灌前就须备好回退手段，否则负收益轮回不到上一生效态。"""
    from msagent.tuner_orchestrator.state import schema

    payload = _redeploy_payload()
    payload.pop("rollback_path")
    errors, _ = schema.validate_redeploy_result(
        payload, path="round-3/redeploy_result.json", round_no=3
    )
    assert any(e.field == "rollback_path" for e in errors)


def test_redeploy_result_requires_single_source():
    """回灌来源须单一：回退要确定恢复哪个代码仓。"""
    from msagent.tuner_orchestrator.state import schema

    errors, _ = schema.validate_redeploy_result(
        _redeploy_payload(source=["vllm-ascend", "cann"]),
        path="round-3/redeploy_result.json",
        round_no=3,
    )
    assert any(e.field == "source" for e in errors)


def test_redeploy_result_warns_without_commit():
    """已合入但未记 commit 只告警不判错：生效态对账会因此失去代码态锚点。"""
    from msagent.tuner_orchestrator.state import schema

    payload = _redeploy_payload()
    payload.pop("commit")
    errors, warnings = schema.validate_redeploy_result(
        payload, path="round-3/redeploy_result.json", round_no=3
    )
    assert errors == [] and warnings


# ------------------------------------------- 控制态的并发打开（P2 批次 4b 前置）


def test_store_enables_wal_for_concurrent_openers(tmp_path):
    """控制态以 WAL 打开，使"一个写者 + 多个读者"可并存。

    它原先假定只有协调器一个使用者。现在至少三方要开它——协调器（读写）、
    `tuner status` / `handoff-prompt`（只读）、暴露 `emit_intent` 的 MCP 服务（写
    intent 事件）。默认 rollback 模式下一个写者会把读者一起挡住。
    """
    store = StateStore(tmp_path / "run", "r1")
    try:
        mode = store._conn.execute("PRAGMA journal_mode").fetchone()[0]  # noqa: SLF001
    finally:
        store.close()
    assert str(mode).lower() == "wal"


def test_store_sets_busy_timeout(tmp_path):
    """设了忙等：并发访问时等待而非立刻抛 database is locked。"""
    from msagent.tuner_orchestrator.state.store import BUSY_TIMEOUT_SEC

    store = StateStore(tmp_path / "run", "r1")
    try:
        value = store._conn.execute("PRAGMA busy_timeout").fetchone()[0]  # noqa: SLF001
    finally:
        store.close()
    assert int(value) == int(BUSY_TIMEOUT_SEC * 1000)


def test_second_opener_can_read_while_first_holds_the_db(tmp_path):
    """第一个使用者持有连接期间，第二个仍能打开并读。

    这正是此前警告过的那个隐患——"别在 run/resume 跑时敲 handoff-prompt"。WAL 之后
    只读命令不再被写者挡住。
    """
    run_dir = tmp_path / "run"
    writer = StateStore(run_dir, "r1")
    writer.create_run(model="demo")
    writer.append_event("probe", {"n": 1})
    try:
        reader = StateStore(run_dir, "r1")
        try:
            run = reader.get_run()
            assert run is not None and run["model"] == "demo"
            assert reader.events(event_type="probe")
        finally:
            reader.close()
    finally:
        writer.close()


def test_writes_from_a_second_opener_are_visible_to_the_first(tmp_path):
    """第二个使用者写入后，第一个能读到——MCP 服务写 intent 事件就靠这条。

    若不可见，协调器在 agent 跑完后重新冻结时会读到过期事实。
    """
    run_dir = tmp_path / "run"
    first = StateStore(run_dir, "r1")
    first.create_run(model="demo")
    try:
        second = StateStore(run_dir, "r1")
        try:
            second.append_event("intent_submitted", {"intent_id": "i-1"})
        finally:
            second.close()
        assert first.events(event_type="intent_submitted")
    finally:
        first.close()


def test_store_lowers_synchronous_in_wal_mode(tmp_path):
    """WAL 下把 synchronous 降到 NORMAL：崩溃后仍不损坏，而每次提交都 fsync
    会让逐条写事件很慢（本控制面每 tick 写多条）。

    **必须在 store 自己的连接上读。** ``synchronous`` 是 per-connection 的——另开一个
    连接去读会拿到那条连接的默认值（通常是 FULL=2），看不到这里设的值。
    ``journal_mode`` 不同，它持久在 db 头里，所以任何连接都读得到。这个区分值得钉住：
    用新连接去"验证" synchronous 是个无效测法，而它看起来很像有效的。
    """
    store = StateStore(tmp_path / "run", "r1")
    try:
        value = store._conn.execute("PRAGMA synchronous").fetchone()[0]  # noqa: SLF001
    finally:
        store.close()
    assert int(value) == 1  # 1 = NORMAL


def test_journal_mode_persists_across_connections(tmp_path):
    """journal_mode 持久在 db 头里，故换连接也读得到 WAL。

    与上一条成对：说明哪个 pragma 可以用新连接验、哪个不行。
    """
    import sqlite3

    run_dir = tmp_path / "run"
    store = StateStore(run_dir, "r1")
    store.close()
    conn = sqlite3.connect(run_dir / "state" / "coordinator.db")
    try:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    finally:
        conn.close()
    assert str(mode).lower() == "wal"


# ------------------------------------------- 任务行 append-only 与序号预留（11-08 件2）


def test_insert_task_refuses_to_overwrite_an_existing_id(store):
    """同 task_id 二次插入被拒（返回 False），先落库那行原样不动。

    旧实现 INSERT OR REPLACE：真机 r2 的 op.plan-0036 于 13:00 succeeded 落
    终稿（libcust_opapi.so 判据面），13:09 同号重放带旧判据把 params/终态/
    finished_at 整行洗掉——判据面静默回退且无痕，attempt-9 才自诊出来。终态
    行从此只增不改，重放的处置权交 Dispatcher.submit 的拒收事件。
    """
    inserted = store.insert_task(
        {
            "task_id": "r001-op.plan-0036",
            "kind": "op.plan",
            "params": {"criterion": "libcust_opapi.so"},
        }
    )
    assert inserted is True
    store.update_task(
        "r001-op.plan-0036", state="succeeded", finished_at="2026-11-08T13:00:00+00:00"
    )
    replayed = store.insert_task(
        {
            "task_id": "r001-op.plan-0036",
            "kind": "op.plan",
            "params": {"criterion": "libopapi_nn.so"},
        }
    )
    assert replayed is False
    row = store.get_task("r001-op.plan-0036")
    assert json.loads(row["params_json"])["criterion"] == "libcust_opapi.so"
    assert row["state"] == "succeeded"
    assert row["finished_at"] == "2026-11-08T13:00:00+00:00"


def test_next_task_seq_reserves_without_rows(store):
    """序号预留式递增：任务行不来也不回退（pending 缓冲期取号不撞车）。

    序号在 route 期分配、任务行到 drain 期才落库，中间隔着通道 pending
    缓冲——旧实现按行数推算，缓冲里的任务隐形，同批第二条同 kind 意图拿到
    同一个号＝同一个 task_id。
    """
    assert store.next_task_seq(1) == 1
    assert store.next_task_seq(1) == 2
    assert store.next_task_seq(1) == 3
    # 行一条没落，第四个号继续前进——洞无害（任务被拒收或提案作废），
    # 唯一性才是要守的
    assert store.next_task_seq(1) == 4
    # 轮别隔离
    assert store.next_task_seq(2) == 1


def test_next_task_seq_backfills_from_legacy_rows(store):
    """老库补种：既有任务行的 id 尾段反解最大序号，新号从其后起。

    老库（本刀前）没有 task_seq 表；首次取号若从 1 起会回撞已有行——严侧
    宁可跳号。非标准 id（手工播种）解析失败即跳过。
    """
    for seq in (1, 2, 7):
        assert (
            store.insert_task({"task_id": f"r001-op.plan-{seq:04d}", "kind": "op.plan"})
            is True
        )
    assert store.next_task_seq(1) == 8
    assert store.next_task_seq(1) == 9


def test_next_task_seq_survives_reopen(tmp_path):
    """预留计数器持久化：重开库（resume 重启形态）后不重发已用号。

    计数器若只在内存里，coordinator 重启即归零——按行数推算的老问题以
    「重启后回撞缓冲期已用号」的形态还魂。
    """
    run_dir = tmp_path / "run"
    first = StateStore(run_dir, "r1")
    try:
        first.create_run(model="demo")
        assert first.next_task_seq(1) == 1
        assert first.next_task_seq(1) == 2
    finally:
        first.close()
    second = StateStore(run_dir, "r1")
    try:
        assert second.next_task_seq(1) == 3
    finally:
        second.close()
