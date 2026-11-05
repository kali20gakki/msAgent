"""生效态对账：观测真机、三值判定、无法判定时拒绝度量（P3 批次 3）。

开工前扫描这批时查出的情况和文档里写的不一样：**比较逻辑早就写完了**
（``state/effective.py::compare`` 的四组指纹逐组比对与三值判定，连 patch 半应用
这个最危险的情形都处理了，还有单测），缺的是两头——

* 没有任何代码去采集它的第二个参数（注释写着"由 Reconciler 采集"，而规则表里没有）
* 没有人消费它的结论

所以这批的工作不是写比较逻辑，而是**写观测器与消费方**。这是同一天遇到的第三个同形
缺陷（前两个是产物 hash 校验、DECIDE 的判定路由）：函数写好了、有单测、生产路径上
一个调用点都没有。

三组用例：观测（量不到的留 None）、对账接线（落盘与上报）、消费（无法判定即阻塞）。
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.phases.predicates import decide_next_phase
from msagent.tuner_orchestrator.state import observe
from msagent.tuner_orchestrator.state.effective import (
    EffectiveState,
    compare,
    fingerprint_dict,
)
from msagent.tuner_orchestrator.state.reconcile import (
    EFFECTIVE_RECONCILE_REL_PATH,
    Reconciler,
)
from msagent.tuner_orchestrator.state.store import StateStore


def run_dir_with_state(tmp_path: Path, **build) -> tuple[Path, EffectiveState]:
    """出：``(run 目录, 已落盘的生效态账本)``。"""
    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    (run_dir / "baseline").mkdir(parents=True)
    state = EffectiveState.build(1, action="keep", **build)
    state.write(run_dir)
    return run_dir, state


def git_repo(tmp_path: Path) -> Path | None:
    """出：一个有一次提交的临时 git 仓；本机没有 git 时为 None。

    用真 git 仓而不是打桩：观测器读的是 ``git rev-parse`` 与 ``git diff`` 的实际
    输出，而那正是"我以为它输出什么"容易错的地方。
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    try:
        for args in (
            ["init", "-q"],
            ["config", "user.email", "t@example.com"],
            ["config", "user.name", "t"],
        ):
            subprocess.run(["git", "-C", str(repo), *args], check=True, timeout=30)
        (repo / "a.txt").write_text("one\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(repo), "add", "."], check=True, timeout=30)
        subprocess.run(
            ["git", "-C", str(repo), "commit", "-q", "-m", "init"],
            check=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return repo


# ------------------------------------------------- 观测


def test_observe_reads_the_real_commit(tmp_path):
    """代码态取自真实的 ``git rev-parse``。"""
    repo = git_repo(tmp_path)
    if repo is None:
        return  # 本机无 git：这一项由真机覆盖
    run_dir, _ = run_dir_with_state(tmp_path)
    actual = observe.observe(run_dir, repo_dir=repo)
    assert actual["commit"] and len(actual["commit"]) == 40


def test_clean_tree_still_reports_a_diff_fingerprint(tmp_path):
    """工作树干净时也给出 diff 摘要，而不是 None。

    **"干净"是一个观测结果，None 表示"没量到"**——两者在对账里的处置不同：前者可以
    与账本比，后者只能当作该项不比。
    """
    repo = git_repo(tmp_path)
    if repo is None:
        return
    run_dir, _ = run_dir_with_state(tmp_path)
    actual = observe.observe(run_dir, repo_dir=repo)
    assert actual["diff_sha256"]


def test_dirty_tree_changes_the_diff_fingerprint(tmp_path):
    """工作树被改动后 diff 摘要随之变化——这是"有未登记改动"的判据。"""
    repo = git_repo(tmp_path)
    if repo is None:
        return
    run_dir, _ = run_dir_with_state(tmp_path)
    before = observe.observe(run_dir, repo_dir=repo)["diff_sha256"]
    (repo / "a.txt").write_text("two\n", encoding="utf-8")
    after = observe.observe(run_dir, repo_dir=repo)["diff_sha256"]
    assert before != after


def test_observe_reports_raw_diff_digest_alongside_the_wrapped_one(tmp_path):
    """观测同时给出 diff 原样摘要（AI 会话交接的 sha256sum 约定）——对账要认
    两种口径，只算包装口径就没得认。干净树（空 diff）下原样口径＝空串的
    sha256，包装口径非空，两者并存且不同。"""
    repo = git_repo(tmp_path)
    if repo is None:
        return
    run_dir, _ = run_dir_with_state(tmp_path)
    actual = observe.observe(run_dir, repo_dir=repo)
    assert actual["diff_sha256_raw"] == hashlib.sha256(b"").hexdigest()
    assert actual["diff_sha256"] == fingerprint_dict({"diff": ""})


def test_compare_accepts_both_diff_digest_conventions():
    """两种写账人两种口径（10-31 1.95 实锤）：执行器记 fingerprint_dict 包装
    口径，AI 会话交接天然给 diff 文件原样 sha256sum。同一工作树下两种账本都
    得判一致——否则 agent 路径每 tick 报「未登记改动」假阳性，并经 rebuildable
    档漏成错判恢复动作。两种口径对全部内容等强度，容双口径不弱化漂移检测。"""
    diff_text = "diff --git a/a.txt b/a.txt\n--- a/a.txt\n+++ b/a.txt\n"
    raw = hashlib.sha256(diff_text.encode("utf-8")).hexdigest()
    wrapped = fingerprint_dict({"diff": diff_text})
    actual = {
        "diff_sha256": wrapped,
        "diff_sha256_raw": raw,
        "bench_lock_sha256": fingerprint_dict({}),
    }
    assert (
        compare(
            EffectiveState.build(1, action="keep", diff_sha256=raw), actual
        ).status
        == "consistent"
    )
    assert (
        compare(
            EffectiveState.build(1, action="keep", diff_sha256=wrapped), actual
        ).status
        == "consistent"
    )
    # 第三种值（谁都没写过的）仍然判不符——容双口径不是不比
    stranger = compare(
        EffectiveState.build(1, action="keep", diff_sha256="0" * 64), actual
    )
    assert stranger.status == "rebuildable"
    assert "diff_sha256 不符" in "; ".join(stranger.mismatches)


def test_missing_repo_leaves_code_state_unmeasured(tmp_path):
    """没给代码仓时代码态留 None，由对账当作"该项不比"。"""
    run_dir, _ = run_dir_with_state(tmp_path)
    actual = observe.observe(run_dir)
    assert actual["commit"] is None and actual["diff_sha256"] is None


def test_observe_reads_service_identity(tmp_path):
    """服务态取自本 run 自己落的 PID 文件与服务登记。

    只读本 run 的文件——禁止按 argv 模式匹配去找服务进程：控制面自身的命令行里就带
    vllm 字样，那样会把自己认成服务。
    """
    run_dir, _ = run_dir_with_state(tmp_path)
    (run_dir / "baseline" / "serve.pid").write_text("4321", encoding="utf-8")
    (run_dir / "baseline" / "service_lease.json").write_text(
        json.dumps({"pid": 4321, "port": 8005}), encoding="utf-8"
    )
    actual = observe.observe(run_dir)
    assert actual["service_pid"] == 4321 and actual["port"] == 8005


def test_observe_only_digests_recorded_binaries(tmp_path):
    """只量账本记过的二进制。

    账本没记过的文件我们不知道它该是什么，量了也无从比对；而"扫一遍整个目录"会把
    无关文件的变化报成不符。
    """
    target = tmp_path / "libdemo.so"
    target.write_bytes(b"binary-one")
    (tmp_path / "unrelated.so").write_bytes(b"whatever")
    run_dir, state = run_dir_with_state(
        tmp_path, binaries=[{"path": str(target), "sha256": "placeholder"}]
    )
    actual = observe.observe(run_dir, recorded=state)
    assert [item["path"] for item in actual["binary"]] == [str(target)]
    assert actual["binary"][0]["sha256"]


def test_recorded_binary_that_vanished_is_reported_as_missing(tmp_path):
    """账本记过但文件已不在时该项摘要为 None——对账据此判不符，这正确。"""
    run_dir, state = run_dir_with_state(
        tmp_path, binaries=[{"path": str(tmp_path / "gone.so"), "sha256": "abc"}]
    )
    actual = observe.observe(run_dir, recorded=state)
    assert actual["binary"][0]["sha256"] is None


def test_patch_marker_means_half_applied(tmp_path):
    """在途标记还在即判半应用。

    标记路径由 :data:`observe.PATCH_APPLY_MARKER` 定义一次，应用方与观测方共用
    ——今天刚因为"转录器读 port 而契约写 service_port"交过一次学费。
    """
    run_dir, _ = run_dir_with_state(tmp_path)
    assert observe.patch_half_applied(run_dir) is False
    marker = run_dir / observe.PATCH_APPLY_MARKER
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("round-1", encoding="utf-8")
    assert observe.patch_half_applied(run_dir) is True
    assert observe.observe(run_dir)["patch_half_applied"] is True


# ------------------------------------------------- 对账接线


def reconciler(run_dir: Path) -> tuple[StateStore, Reconciler]:
    """出：``(控制态, 校准器)``；健康采样关掉以免干扰本组断言。"""
    store = StateStore(run_dir, run_dir.name)
    store.create_run(model="demo")
    return store, Reconciler(run_dir, store, enable_health_sampling=False)


def test_reconcile_writes_the_verdict_to_disk(tmp_path):
    """对账结论落 ``state/effective_reconcile.json``。

    **必须落盘**：阶段判定是纯函数不做 IO，而对账要跑 git 与算摘要；两者经产物相接。
    观测值一并留下，因为"它当时量到了什么"是事后唯一能复查的依据。
    """
    run_dir, _ = run_dir_with_state(tmp_path)
    store, rec = reconciler(run_dir)
    try:
        rec.run()
        payload = json.loads(
            (run_dir / EFFECTIVE_RECONCILE_REL_PATH).read_text(encoding="utf-8")
        )
        assert payload["status"] in {"consistent", "rebuildable", "undecidable"}
        assert "observed" in payload
    finally:
        store.close()


def test_half_applied_patch_is_reported_as_undecidable(tmp_path):
    """半应用 patch 判无法判定，并单列上报。

    与"不符"分开：不符知道怎么恢复（重启、重部署），而无法判定时**代码态是未知的
    而不是错的**，此刻任何度量都不可信。
    """
    run_dir, _ = run_dir_with_state(tmp_path)
    marker = run_dir / observe.PATCH_APPLY_MARKER
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("round-1", encoding="utf-8")
    store, rec = reconciler(run_dir)
    try:
        report = rec.run()
        assert report.effective_undecidable
        assert report.effective_mismatches == []
        assert report.acted and "无法判定" in report.summary()
    finally:
        store.close()


def test_service_only_mismatch_is_rebuildable_not_blocking(tmp_path):
    """只有服务态不符时判可重建，不进无法判定那一档。"""
    run_dir, state = run_dir_with_state(tmp_path, service_pid=999001, port=8005)
    store, rec = reconciler(run_dir)
    try:
        report = rec.run()
        assert report.effective_undecidable == []
        assert report.effective_mismatches
    finally:
        store.close()


def test_no_ledger_and_no_patch_means_nothing_to_reconcile(tmp_path):
    """既无账本又无在途 patch 时不写噪声——首轮还没 keep 过，基线态就是起点。"""
    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    store, rec = reconciler(run_dir)
    try:
        report = rec.run()
        assert report.effective_mismatches == []
        assert not (run_dir / EFFECTIVE_RECONCILE_REL_PATH).exists()
    finally:
        store.close()


# ------------------------------------------------- 消费


def test_undecidable_blocks_every_phase():
    """无法判定时每个阶段都拦——此刻测出来的数字会被当成结论记进账本。"""
    for phase in (pm.BASELINE, pm.PROFILE, pm.E2E_VALIDATE, pm.DECIDE):
        decision = decide_next_phase(
            {"phase": phase, "effective_undecidable": "patch 处于半应用状态"}
        )
        assert decision is not None, f"{phase} 没有拦住"
        assert decision.blocked_reason == "BLOCKED_RECONCILE"
        assert "半应用" in decision.detail
        # 阻塞说明须带处置路径：半应用不是"等着就会好"的态，要给出路
        assert "resume --unblock" in decision.detail


def test_rebuildable_does_not_block():
    """可重建不拦——它能自动恢复，拦住整个流程是过度反应。"""
    assert (
        decide_next_phase({"phase": pm.BASELINE, "effective_undecidable": ""}) is None
    )


def test_coordinator_reads_the_verdict_through_the_real_path(tmp_path):
    """协调器的 ``_effective_undecidable`` 真的从对账产物里读。

    手搭冻结输入会把"对账落盘 → 冻结读出"这条链绕过去——那正是上一轮栽在工具目录
    上的那类夹具不保真。
    """
    from msagent.tuner_orchestrator.coordinator import Coordinator
    from msagent.tuner_orchestrator.executors.base import ExecutorDeps

    run_dir, _ = run_dir_with_state(tmp_path)
    store = StateStore(run_dir, "tuner-demo")
    store.create_run(model="demo")
    store.close()
    (run_dir / EFFECTIVE_RECONCILE_REL_PATH).write_text(
        json.dumps({"status": "undecidable", "detail": "patch 半应用", "observed": {}}),
        encoding="utf-8",
    )
    coordinator = Coordinator(
        run_dir,
        "tuner-demo",
        params={"intent": {"mode": "full_loop"}},
        deps=ExecutorDeps(run_dir=run_dir, http_post=lambda url, timeout: 200),
    )
    try:
        assert coordinator._effective_undecidable() == "patch 半应用"  # noqa: SLF001
    finally:
        coordinator.close()


def test_consistent_verdict_is_not_blocking(tmp_path):
    """一致时不拦——钉住上面那条不是靠"一律拦"实现的。"""
    from msagent.tuner_orchestrator.coordinator import Coordinator
    from msagent.tuner_orchestrator.executors.base import ExecutorDeps

    run_dir, _ = run_dir_with_state(tmp_path)
    store = StateStore(run_dir, "tuner-demo")
    store.create_run(model="demo")
    store.close()
    (run_dir / EFFECTIVE_RECONCILE_REL_PATH).write_text(
        json.dumps({"status": "consistent", "detail": "四组指纹全部一致"}),
        encoding="utf-8",
    )
    coordinator = Coordinator(
        run_dir,
        "tuner-demo",
        params={"intent": {"mode": "full_loop"}},
        deps=ExecutorDeps(run_dir=run_dir, http_post=lambda url, timeout: 200),
    )
    try:
        assert coordinator._effective_undecidable() == ""  # noqa: SLF001
    finally:
        coordinator.close()


# ------------------------------------------------- 回退不再静默跳过校验


def test_rollback_verifies_without_an_injected_probe(tmp_path):
    """没有注入采集函数时，回退**自己去量**，而不是跳过校验。

    原先 ``probe`` 不给就跳过，还在指标里写"跳过"——生产路径上回退完成后从不校验，
    而回退失败却表现为成功，后面每一轮都建立在错误的代码态上。
    """
    from msagent.tuner_orchestrator.executors import rollback
    from msagent.tuner_orchestrator.executors.base import ExecutorDeps
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    repo = git_repo(tmp_path)
    if repo is None:
        return
    commit = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        timeout=30,
    ).stdout.strip()
    run_dir, _ = run_dir_with_state(tmp_path, repo=str(repo), commit=commit)

    task = Task(
        task_id="rb1",
        kind="rollback.execute",
        params={"repo_dir": str(repo), "restart_service": False},
    )
    deps = ExecutorDeps(run_dir=run_dir, http_post=lambda url, timeout: 200)
    result = rollback.execute(RunnerContext(task=task, run_dir=run_dir), deps)
    assert result.metrics["steps"]["verify"] != "跳过（未提供实际状态采集）"
    # 门禁的两个输入此前无产出方，ROLLBACK 因此走不出去；现在由执行器如实给出
    assert result.metrics["rollback_executed"] is True
    assert "rollback_verified" in result.metrics


def test_rollback_discards_staged_new_files_via_the_created_ledger(tmp_path):
    """回退矩阵第三格（真机 1.95 round-4 ROLLBACK 0024 三连熔断、qwen 取证）：
    agent 把新建文件 ``git add`` 进索引——``checkout -- .`` 会从索引把它落回
    来、untracked 扫描又看不见，复验三连判"仍有已跟踪改动未恢复"→熔断。修法
    ＝rollback 从各轮 edit.json 收获新建名单（REJECT 弧 ``_revert_round_edit``
    撤的同一份账）交给 ``revert_tree`` 连索引一并摘除。
    """
    from msagent.tuner_orchestrator.executors import rollback
    from msagent.tuner_orchestrator.executors.base import ExecutorDeps
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    repo = git_repo(tmp_path)
    if repo is None:
        return
    commit = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        timeout=30,
    ).stdout.strip()
    run_dir, _ = run_dir_with_state(tmp_path, repo=str(repo), commit=commit)

    # agent 在主树上新建并暂存（A 态）——edit.json 记的账就是名单源
    (repo / "gdn_rearrange.py").write_text("new\n", encoding="utf-8")
    subprocess.run(
        ["git", "-C", str(repo), "add", "gdn_rearrange.py"],
        check=True,
        capture_output=True,
        timeout=30,
    )
    edit_dir = run_dir / "round-1" / "tuning" / "gdn" / "rounds" / "1"
    edit_dir.mkdir(parents=True)
    (edit_dir / "edit.json").write_text(
        json.dumps({"tree": str(repo), "untracked_not_in_diff": ["gdn_rearrange.py"]}),
        encoding="utf-8",
    )

    task = Task(
        task_id="rb2",
        kind="rollback.execute",
        params={"repo_dir": str(repo), "restart_service": False},
    )
    deps = ExecutorDeps(run_dir=run_dir, http_post=lambda url, timeout: 200)
    result = rollback.execute(RunnerContext(task=task, run_dir=run_dir), deps)
    assert result.ok, result.error
    assert result.metrics["rollback_verified"] is True
    assert not (repo / "gdn_rearrange.py").exists()
    porcelain = subprocess.run(
        ["git", "-C", str(repo), "status", "--porcelain"],
        capture_output=True,
        text=True,
        timeout=30,
    ).stdout
    assert porcelain.strip() == "", (
        f"索引残页会让复验永远判未恢复（三连熔断的形状）：{porcelain!r}"
    )


def test_rollback_sweeps_staged_files_blind_to_the_created_ledger(tmp_path):
    """收获面完备层（真机 1.95 round-4 的实际产物形状、qwen 取证）：agent
    先 ``git add`` 再让 op.edit 取 diff——新文件进了索引与 patch、
    ``untracked`` 名单为空，``proposal.py`` 只在非空时才写
    ``untracked_not_in_diff``，机器上两轮 edit.json **均无此键**。只读存盘字
    段的收获面在这形状上名单空、活体验刀收获不到；动态层按 git 真态取名单
    （A 家族＝索引里 HEAD 外新条目）连索引摘除，rollback 才真能收口。
    """
    from msagent.tuner_orchestrator.executors import rollback
    from msagent.tuner_orchestrator.executors.base import ExecutorDeps
    from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

    repo = git_repo(tmp_path)
    if repo is None:
        return
    commit = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        timeout=30,
    ).stdout.strip()
    run_dir, _ = run_dir_with_state(tmp_path, repo=str(repo), commit=commit)

    # 机器形状：staged A 态残留在树、edit.json 有 tree 但**没有**名单键
    (repo / "gdn_rearrange.py").write_text("new\n", encoding="utf-8")
    subprocess.run(
        ["git", "-C", str(repo), "add", "gdn_rearrange.py"],
        check=True,
        capture_output=True,
        timeout=30,
    )
    edit_dir = run_dir / "round-1" / "tuning" / "gdn" / "rounds" / "1"
    edit_dir.mkdir(parents=True)
    (edit_dir / "edit.json").write_text(
        json.dumps({"tree": str(repo)}),
        encoding="utf-8",
    )

    task = Task(
        task_id="rb3",
        kind="rollback.execute",
        params={"repo_dir": str(repo), "restart_service": False},
    )
    deps = ExecutorDeps(run_dir=run_dir, http_post=lambda url, timeout: 200)
    result = rollback.execute(RunnerContext(task=task, run_dir=run_dir), deps)
    assert result.ok, result.error
    assert result.metrics["rollback_verified"] is True
    assert not (repo / "gdn_rearrange.py").exists(), (
        "无键形状下名单收获为空——文件必须由动态层按 git 真态摘除"
    )
    porcelain = subprocess.run(
        ["git", "-C", str(repo), "status", "--porcelain"],
        capture_output=True,
        text=True,
        timeout=30,
    ).stdout
    assert porcelain.strip() == "", f"回退后树未净：{porcelain!r}"
    restore_steps = result.metrics["steps"]["restore_code"]
    assert "动态摘除" in restore_steps and "gdn_rearrange.py" in restore_steps, (
        "动态摘除名单要进 steps 明细——活体验刀的判读面就在这里"
    )
