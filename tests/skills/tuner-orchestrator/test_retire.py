"""退役清理钩子（``retire_run``）的用例。

**用真 git 仓**（同 test_patch 的纪律）：这组用例验的是「按账收走自己的、
账外不动」在真 git 上的行为——把 git 换成假执行器，验的就只是想象。#57 真机
案（退役 run 的 csrc 遗留堵死下一个 run 的净树门）的清理正是要落到真树上的
两类动作：checkout 已跟踪改动＋按名单删新建文件，都只有真 git 说得上话。

活 run 拒收在 CLI 层，接线用例在 test_cli（retire 拒活进程＋全链走通）。
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from msagent.tuner_orchestrator.executors import patch as pt
from msagent.tuner_orchestrator.executors.base import ExecutorDeps
from msagent.tuner_orchestrator.executors.rebuild import CLASS_VLLM_ASCEND_CSRC
from msagent.tuner_orchestrator.retire import retire_run
from msagent.tuner_orchestrator.state.store import StateStore

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None, reason="本机没有 git，这组用例要验 git 的真实行为"
)


def _git(cwd: Path, *args: str) -> None:
    """入：``cwd`` 工作目录、``args`` git 参数。出：无（失败即抛）。"""
    subprocess.run(
        [
            "git",
            "-c",
            "user.email=t@example.com",
            "-c",
            "user.name=t",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        cwd=cwd,
        check=True,
        capture_output=True,
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """出：一个有基线提交的 vllm-ascend 形态 git 仓（csrc/ 在场）。"""
    root = tmp_path / "va"
    (root / "csrc").mkdir(parents=True)
    _git(root, "init", "-q", "-b", "main")
    (root / "csrc" / "kernel.h").write_text("int base = 1;\n", encoding="utf-8")
    (root / "foreign.py").write_text("f = 0\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "init")
    return root


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    """出：建好控制态的 run 目录（StateStore 落 state/coordinator.db＋events/）。"""
    run = tmp_path / "run"
    run.mkdir()
    store = StateStore(run, run.name)
    store.create_run(model="Qwen3-8B", intent={})
    store.update_run(current_phase="OPERATOR_TUNING", round_no=2, stop_reason="blocked")
    store.close()
    return run


def _seed_round(
    run_dir: Path,
    op: str,
    index: int,
    *,
    tree: Path,
    diff_paths: list[str],
    created: list[str] | None = None,
) -> Path:
    """落一份轮记录（patch.diff＋edit.json）：机器记过账的编辑。"""
    rounds = run_dir / "round-1" / "tuning" / op / "rounds" / str(index)
    rounds.mkdir(parents=True)
    body = "".join(
        f"diff --git a/{p} b/{p}\n"
        f"--- a/{p}\n"
        f"+++ b/{p}\n"
        "@@ -1 +1 @@\n"
        "-x\n"
        "+y\n"
        for p in diff_paths
    )
    (rounds / "patch.diff").write_text(body, encoding="utf-8")
    record: dict[str, object] = {"tree": str(tree)}
    if created:
        record["untracked_not_in_diff"] = list(created)
    (rounds / "edit.json").write_text(
        json.dumps(record, ensure_ascii=False), encoding="utf-8"
    )
    return rounds


def _seed_stamp(
    rounds_dir: Path,
    *,
    cls: str,
    artifacts: list[Path],
    built_at: float,
    install_path: str | None = None,
    tree: Path | None = None,
    touched: list[str] | None = None,
    created: list[str] | None = None,
) -> None:
    """落一份 rebuild_stamp（产物面的账＋可选的编辑账三键）。

    ``tree``/``touched``/``created``＝账本完整性刀后 stamp 自带的编辑账：
    工作树现抄通道（无 patch.diff/edit.json 落轮产物）的 run 只有这个树账。
    """
    payload = {
        "fingerprint": "fp",
        "class": cls,
        "op": "OPX",
        "compile_target": "OPX",
        "install_path": install_path,
        "artifacts": [str(item) for item in artifacts],
        "built_at": built_at,
    }
    if tree is not None:
        payload["tree"] = str(tree)
    if touched is not None:
        payload["touched"] = list(touched)
    if created is not None:
        payload["created"] = list(created)
    (Path(rounds_dir) / "rebuild_stamp.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )


def _events(run_dir: Path, event_type: str) -> list[dict]:
    """直读事件流（jsonl）：与 CLI 的 follow 通道同源，不占 DB 句柄。"""
    rows = []
    path = run_dir / "events" / "events.jsonl"
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("type") == event_type:
            rows.append(row)
    return rows


# ---------------------------------------------------------------- 树面


def test_retire_reverts_recorded_edits_and_spares_foreign(repo, run_dir):
    """#57 形状的树面：账内（csrc 编辑＋新建文件）收走；账外已跟踪改动在场
    时整树跳过、逐条点名——revert_tree 是整树洗，带着账外执行会毁掉别人的
    现场。账外撤走后重跑即收口：本 run 的遗留恢复、名单外未跟踪不碰。"""
    _seed_round(
        run_dir,
        "OPX",
        1,
        tree=repo,
        diff_paths=["csrc/kernel.h"],
        created=["new_util.py"],
    )
    (repo / "csrc" / "kernel.h").write_text("int patched = 2;\n", encoding="utf-8")
    (repo / "new_util.py").write_text("n = 1\n", encoding="utf-8")
    (repo / "bystander.txt").write_text("别人的东西\n", encoding="utf-8")
    (repo / "foreign.py").write_text("f = 1\n", encoding="utf-8")

    store = StateStore(run_dir, run_dir.name)
    try:
        first = retire_run(store, run_dir, deps=ExecutorDeps(run_dir=run_dir))
        # 账外在场：整树跳过、逐条点名，一个字节都不动
        assert len(first["trees"]) == 1
        row = first["trees"][0]
        assert row["action"] == "skipped_foreign"
        assert row["foreign"] == ["foreign.py"]
        assert (
            (repo / "csrc" / "kernel.h").read_text(encoding="utf-8")
            == "int patched = 2;\n"
        )
        assert (repo / "foreign.py").read_text(encoding="utf-8") == "f = 1\n"
        assert (repo / "new_util.py").is_file()

        # 账外撤走（人工处置后），重跑即按账收口
        _git(repo, "checkout", "--", "foreign.py")
        second = retire_run(store, run_dir, deps=ExecutorDeps(run_dir=run_dir))
        assert second["trees"][0]["action"] == "reverted"
        assert (
            (repo / "csrc" / "kernel.h").read_text(encoding="utf-8") == "int base = 1;\n"
        )
        assert not (repo / "new_util.py").exists()
        # 名单外的未跟踪文件不碰——?? 不可归因、禁宽扫
        assert (repo / "bystander.txt").is_file()
        assert pt.tree_status(ExecutorDeps(run_dir=run_dir), repo).modified == []
    finally:
        store.close()


def test_retire_clean_tree_reported_as_clean(repo, run_dir):
    """账内无残留（树本来干净）报 clean 不翻账；事件每次执行各落一条。"""
    _seed_round(run_dir, "OPX", 1, tree=repo, diff_paths=["csrc/kernel.h"])
    store = StateStore(run_dir, run_dir.name)
    try:
        first = retire_run(store, run_dir, deps=ExecutorDeps(run_dir=run_dir))
        second = retire_run(store, run_dir, deps=ExecutorDeps(run_dir=run_dir))
        assert [row["action"] for row in first["trees"]] == ["clean"]
        assert [row["action"] for row in second["trees"]] == ["clean"]
        events = _events(run_dir, "run_retired")
        assert len(events) == 2, "每次退役清理各落一条 run_retired（幂等≠静默）"
        payload = events[0]["payload"]
        assert payload["trees"] == [{"tree": str(repo), "action": "clean"}]
        assert events[0]["phase"] == "OPERATOR_TUNING"
        assert events[0]["round_no"] == 2
        assert payload["purged"] is False
    finally:
        store.close()


def test_retire_without_any_records_is_an_honest_noop(run_dir):
    """没在任何树上记过账的 run：树面/产物面都报无可清项，事件照落。"""
    store = StateStore(run_dir, run_dir.name)
    try:
        report = retire_run(store, run_dir, deps=ExecutorDeps(run_dir=run_dir))
        assert report["trees"] == []
        assert report["artifacts"] == []
        assert report["stray"] == []
        assert len(_events(run_dir, "run_retired")) == 1
    finally:
        store.close()


def test_retire_stamp_carried_edit_account_reverts_pre_submit_edits(repo, run_dir):
    """170606 形状（账本完整性刀的靶场）：工作树现抄通道的编辑没落轮产物
    （无 patch.diff/edit.json——编辑未提交 run 就死/退役了），但重建过、stamp
    在——stamp 自带的编辑账（tree/touched/created）让退役清理仍按账收走，
    不再是「守卫必跳、人工兜底」。守卫照常拦账外改动；新建件按 created 名单
    删；touched 记的是与 facts 同构的合并面（含新建件），如实照录。"""
    rounds = run_dir / "round-1" / "tuning" / "OPX" / "rounds" / "1"
    rounds.mkdir(parents=True)
    artifact = repo / "build" / "gen_demo.so"
    artifact.parent.mkdir(exist_ok=True)
    artifact.write_text("x", encoding="utf-8")
    os.utime(artifact, (1000.0, 1000.0))
    _seed_stamp(
        rounds,
        cls=CLASS_VLLM_ASCEND_CSRC,
        artifacts=[artifact],
        built_at=5000.0,
        tree=repo,
        touched=["csrc/kernel.h", "gen_new.py"],
        created=["gen_new.py"],
    )
    (repo / "csrc" / "kernel.h").write_text("int patched = 2;\n", encoding="utf-8")
    (repo / "gen_new.py").write_text("n = 1\n", encoding="utf-8")
    (repo / "foreign.py").write_text("f = 1\n", encoding="utf-8")

    store = StateStore(run_dir, run_dir.name)
    try:
        first = retire_run(store, run_dir, deps=ExecutorDeps(run_dir=run_dir))
        # 守卫照常：账外已跟踪改动在场即跳过整树、逐条点名（有 stamp 树账
        # 不等于可以带着别人的现场整树洗）
        assert len(first["trees"]) == 1
        row = first["trees"][0]
        assert row["action"] == "skipped_foreign"
        assert row["foreign"] == ["foreign.py"]
        assert (
            (repo / "csrc" / "kernel.h").read_text(encoding="utf-8")
            == "int patched = 2;\n"
        )

        # 账外撤走后重跑：stamp 的编辑账生效——编辑复原、新建件按名单删、
        # 产物按 mtime 分界 purge
        _git(repo, "checkout", "--", "foreign.py")
        second = retire_run(
            store, run_dir, purge=True, deps=ExecutorDeps(run_dir=run_dir)
        )
        assert second["trees"][0]["action"] == "reverted"
        assert (
            (repo / "csrc" / "kernel.h").read_text(encoding="utf-8") == "int base = 1;\n"
        )
        assert not (repo / "gen_new.py").exists()
        assert not artifact.exists()
        assert pt.tree_status(ExecutorDeps(run_dir=run_dir), repo).modified == []
    finally:
        store.close()


def test_retire_reports_beyond_account_files_with_provenance(repo, run_dir, tmp_path):
    """170606 事故的可见性面：产物共同目录里**账外**的文件由机器点名＋对照
    判定。stamp 只记编译目标命名的产物件，同目录下的出厂标配不在任何账里
    ——机器此前对它们只字不提，人工兜底「残余＝run 产物」的误判由此而生。
    对照根（别的机器/容器/安装面的同构产物目录）下同名在位＝出厂标配嫌疑
    勿删；未命中＝来历不明删前定谳。机器不删任何账外件（只报告纪律延伸）。"""
    rounds = _seed_round(run_dir, "OPX", 1, tree=repo, diff_paths=["csrc/kernel.h"])
    (run_dir / "baseline").mkdir()
    (run_dir / "baseline" / "resolved.json").write_text(
        json.dumps({"vllm_ascend_root": str(repo)}, ensure_ascii=False),
        encoding="utf-8",
    )
    product_dir = (
        repo / "vllm_ascend" / "_cann_ops_custom" / "vendors" / "custom_transformer"
    )
    mine = product_dir / "OPX" / "kernel_OPX.so"  # 账内：stamp 记账产物
    gen = product_dir / "gen" / "gen_OPX.o"  # 账内：跨子目录 → 共同根＝product_dir
    factory = product_dir / "op_api" / "lib" / "libcust_opapi.so"  # 账外：出厂标配
    leftover = product_dir / "gen_leftover.o"  # 账外：编译中间件（无对照）
    for path in (mine, gen, factory, leftover):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x", encoding="utf-8")
    _seed_stamp(
        rounds, cls=CLASS_VLLM_ASCEND_CSRC, artifacts=[mine, gen], built_at=5000.0
    )
    mirror = tmp_path / "mirror" / "custom_transformer"  # 对照根＝别机同构目录
    (mirror / "op_api" / "lib").mkdir(parents=True)
    (mirror / "op_api" / "lib" / "libcust_opapi.so").write_text("y", encoding="utf-8")

    store = StateStore(run_dir, run_dir.name)
    try:
        report = retire_run(
            store,
            run_dir,
            deps=ExecutorDeps(run_dir=run_dir),
            provenance_roots=[str(mirror)],
        )
        rows = report["beyond_account"]
        assert len(rows) == 1
        assert rows[0]["dir"] == str(product_dir)
        assert set(rows[0]["beyond_account"]) == {str(factory), str(leftover)}
        verdict = rows[0]["provenance"][str(factory)]
        assert verdict["status"] == "standard_suspect"
        assert verdict["hits"] == [str(mirror)]
        assert rows[0]["provenance"][str(leftover)]["status"] == "unknown"
        # 账外件一个不删——只报告纪律（purge=False 更不该碰它们）
        assert factory.is_file() and leftover.is_file()
        # 事件面带分类计数＋嫌疑件点名（审计可读，不带全清单）
        event = _events(run_dir, "run_retired")[-1]["payload"]
        assert event["beyond_account"][0]["count"] == 2
        assert event["beyond_account"][0]["standard_suspect"] == [str(factory)]
        assert event["beyond_account"][0]["unknown"] == [str(leftover)]
    finally:
        store.close()


def test_retire_beyond_account_is_silent_without_claims_or_extras(repo, run_dir):
    """账外面缺省静音：无 stamp 记账（claims 空）或产物目录里全是账内件时
    不产 beyond_account 行——报告不为「什么都没有」制造噪音。"""
    rounds = _seed_round(run_dir, "OPX", 1, tree=repo, diff_paths=["csrc/kernel.h"])
    (run_dir / "baseline").mkdir()
    (run_dir / "baseline" / "resolved.json").write_text(
        json.dumps({"vllm_ascend_root": str(repo)}, ensure_ascii=False),
        encoding="utf-8",
    )
    store = StateStore(run_dir, run_dir.name)
    try:
        # 无 stamp：claims 空 → 无盘点行
        report = retire_run(store, run_dir, deps=ExecutorDeps(run_dir=run_dir))
        assert report["beyond_account"] == []

        # 有 stamp、共同目录里只有账内件 → 无盘点行（扫了、extra 空）
        mine = repo / "build" / "kernel_OPX.so"
        aux = repo / "build" / "kernel_OPX_aux.so"
        mine.parent.mkdir(parents=True)
        mine.write_text("x", encoding="utf-8")
        aux.write_text("x", encoding="utf-8")
        _seed_stamp(
            rounds, cls=CLASS_VLLM_ASCEND_CSRC, artifacts=[mine, aux], built_at=5000.0
        )
        report = retire_run(store, run_dir, deps=ExecutorDeps(run_dir=run_dir))
        assert report["beyond_account"] == []
    finally:
        store.close()


# ---------------------------------------------------------------- 产物面


def test_retire_artifacts_report_first_and_purge_respects_mtime(repo, run_dir):
    """产物面三分＋报告优先：早于 built_at＝本 run 构建所写＝candidate（缺省
    只报告、--purge 才删）；不早于 built_at＝已被后续构建覆盖＝spared（活产物
    一律不动）；已不在＝gone。隔离安装 stamp 只报数不删（产物随 run 目录留
    档）。mtime 用显式 utime 定值——判据是先后关系，不跟实时钟对表。"""
    rounds = _seed_round(run_dir, "OPX", 1, tree=repo, diff_paths=["csrc/kernel.h"])
    build = repo / "build"
    build.mkdir()
    mine = build / "mine.so"  # 本 run 构建所写：mtime 早于 stamp 的 built_at
    overwritten = build / "overwritten.so"  # 已被后续构建覆盖：晚于 built_at
    gone = build / "gone.so"  # 已不在（此前清理或随树恢复）
    for path in (mine, overwritten):
        path.write_text("x", encoding="utf-8")
    os.utime(mine, (1000.0, 1000.0))
    os.utime(overwritten, (9000.0, 9000.0))
    _seed_stamp(
        rounds,
        cls=CLASS_VLLM_ASCEND_CSRC,
        artifacts=[mine, overwritten, gone],
        built_at=5000.0,
    )
    # 隔离安装（ops 链）：stamp 落在另一轮、无 patch 同席（会话内通道形状）
    rounds2 = run_dir / "round-2" / "tuning" / "OPX" / "rounds" / "2"
    rounds2.mkdir(parents=True)
    isolated = rounds2 / "rebuild-opp" / "vendors"
    isolated.mkdir(parents=True)
    isolated.joinpath("pkg.so").write_text("x", encoding="utf-8")
    _seed_stamp(
        rounds2,
        cls="cann_builtin",
        artifacts=[isolated / "pkg.so"],
        built_at=5000.0,
        install_path=str(isolated.parent),
    )

    store = StateStore(run_dir, run_dir.name)
    try:
        first = retire_run(store, run_dir, deps=ExecutorDeps(run_dir=run_dir))
        verdicts = {row["path"]: row["verdict"] for row in first["artifacts"]}
        assert verdicts[str(mine)] == "candidate"
        assert verdicts[str(overwritten)] == "spared"
        assert verdicts[str(gone)] == "gone"
        assert mine.is_file() and overwritten.is_file(), "缺省只报告，不删"
        assert len(first["run_scoped"]) == 1
        assert isolated.joinpath("pkg.so").is_file()
        payload = _events(run_dir, "run_retired")[0]["payload"]
        assert payload["artifacts"]["candidates"] == [str(mine)]
        assert payload["artifacts"]["spared"] == [str(overwritten)]
        assert payload["artifacts"]["gone"] == [str(gone)]
        assert payload["artifacts"]["run_scoped"] == 1

        second = retire_run(store, run_dir, purge=True, deps=ExecutorDeps(run_dir=run_dir))
        verdicts = {row["path"]: row["verdict"] for row in second["artifacts"]}
        assert verdicts[str(mine)] == "purged"
        assert not mine.exists(), "--purge 删的恰是账内产物"
        assert verdicts[str(overwritten)] == "spared"
        assert overwritten.is_file(), "已被后续构建覆盖的活产物 --purge 也不动"
        assert verdicts[str(gone)] == "gone"
        assert isolated.joinpath("pkg.so").is_file(), "隔离安装随档留底，不删"
    finally:
        store.close()


def test_retire_stamp_without_patch_attaches_by_prefix_and_leaves_stray_alone(
    repo, run_dir
):
    """run_test 会话内通道的 stamp（轮目录无 patch.diff）：编辑没记过账，但
    产物按可编辑树前缀仍能归账照收；归不进任何树的只报告、--purge 也不碰
    ——删一个不知是谁的产物，没有账可对。"""
    (run_dir / "baseline").mkdir()
    (run_dir / "baseline" / "resolved.json").write_text(
        json.dumps({"vllm_ascend_root": str(repo)}, ensure_ascii=False),
        encoding="utf-8",
    )
    lone_rounds = run_dir / "round-1" / "tuning" / "OPX" / "rounds" / "3"
    lone_rounds.mkdir(parents=True)
    claimed = repo / "build" / "claimed.so"  # 前缀落在可编辑树内 → 归账
    claimed.parent.mkdir(exist_ok=True)
    claimed.write_text("x", encoding="utf-8")
    os.utime(claimed, (1000.0, 1000.0))
    elsewhere = run_dir.parent / "elsewhere" / "loose.so"  # 归不进任何树 → stray
    elsewhere.parent.mkdir(parents=True)
    elsewhere.write_text("x", encoding="utf-8")
    _seed_stamp(
        lone_rounds,
        cls=CLASS_VLLM_ASCEND_CSRC,
        artifacts=[claimed, elsewhere],
        built_at=5000.0,
    )

    store = StateStore(run_dir, run_dir.name)
    try:
        report = retire_run(
            store, run_dir, purge=True, deps=ExecutorDeps(run_dir=run_dir)
        )
        verdicts = {row["path"]: row["verdict"] for row in report["artifacts"]}
        assert verdicts[str(claimed)] == "purged"
        assert not claimed.exists()
        assert str(elsewhere) not in verdicts, "stray 不进产物面清点——没有账可对"
        assert any("loose.so" in item for item in report["stray"])
        assert elsewhere.is_file(), "归属不明只报告，--purge 也不动"
        assert [row["tree"] for row in report["trees"]] == [str(repo)]
    finally:
        store.close()


def test_retire_purging_created_file_and_artifact_is_idempotent(repo, run_dir):
    """幂等第二刀：第一刀收走的（新建文件＋产物）第二刀报已净/已不在，不翻
    账也不炸。"""
    rounds = _seed_round(
        run_dir,
        "OPX",
        1,
        tree=repo,
        diff_paths=["csrc/kernel.h"],
        created=["scratch.py"],
    )
    (repo / "scratch.py").write_text("s = 1\n", encoding="utf-8")
    artifact = repo / "build" / "a.so"
    artifact.parent.mkdir()
    artifact.write_text("x", encoding="utf-8")
    os.utime(artifact, (1000.0, 1000.0))
    _seed_stamp(
        rounds, cls=CLASS_VLLM_ASCEND_CSRC, artifacts=[artifact], built_at=5000.0
    )

    store = StateStore(run_dir, run_dir.name)
    try:
        first = retire_run(store, run_dir, purge=True, deps=ExecutorDeps(run_dir=run_dir))
        assert first["trees"][0]["action"] == "reverted"
        assert not (repo / "scratch.py").exists()
        assert not artifact.exists()
        second = retire_run(store, run_dir, purge=True, deps=ExecutorDeps(run_dir=run_dir))
        assert second["trees"][0]["action"] == "clean"
        assert [row["verdict"] for row in second["artifacts"]] == ["gone"]
        assert len(_events(run_dir, "run_retired")) == 2
    finally:
        store.close()
