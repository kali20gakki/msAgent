"""keep 物化（commit 转正）的用例：转正、存活、周边与迁移门。

**用真 git 仓**（与 test_patch.py 同一条理由）：这组要验的恰是 git 自己的行为
——commit 之后 porcelain 的 modified 是否清空、``checkout -- .`` 是否绕过已转正
内容、``git diff`` 是否只量未提交面。把 git 换成假的，验的就只是想象。

移交刀形钉的三件事各有一条直测：

- **转正清脏树**——op.baseline 的脏树前置只看 modified（真机 27B 即撞停在此），
  commit 后 modified 为空、前置过；
- **转正内容在后续轮回退中存活**——revert_tree 只丢未提交，rollback 的防御性
  切提交回到的是上一个转正态而非把树整个抹回初始；
- **下一轮不混已转正内容**——generate_diff 量未提交面，转正后树回干净基线。

第四件（生效态指针改写）是落码时的实害发现：commit 后账本不改写，下一轮对账会把
「账本记带 diff 的态 vs 实际干净树」判 rebuildable，触发一次完全不必要的错恢复
——用 compare 的正反两面对照钉住。规划器与谓词门（物化未毕不迁移、两条出口都
等）在同文件收口，便于与执行器面对照读。
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from msagent.tuner_orchestrator.executors import keep
from msagent.tuner_orchestrator.executors import patch as pt
from msagent.tuner_orchestrator.executors.base import (
    ERROR_CONTRACT,
    ERROR_ENVIRONMENT,
    ExecutorDeps,
)
from msagent.tuner_orchestrator.phases import handlers
from msagent.tuner_orchestrator.phases import model as pm
from msagent.tuner_orchestrator.phases.predicates import (
    decide_next_phase,
    freeze_predicate_inputs,
)
from msagent.tuner_orchestrator.state.effective import EffectiveState, fingerprint_dict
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


def _head(repo: Path) -> str:
    """出：该仓当前 HEAD 全长。"""
    out = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
    )
    return out.stdout.decode().strip()


def _commit_message(repo: Path) -> str:
    """出：最近一次提交的完整 message（UTF-8，message 是多行 provenance）。"""
    out = subprocess.run(
        ["git", "-C", str(repo), "log", "-1", "--format=%B"],
        check=True,
        capture_output=True,
    )
    return out.stdout.decode(encoding="utf-8", errors="replace")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """出：一个有一次提交、工作树干净的 git 仓。"""
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    (root / "kernel.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "init")
    return root


@pytest.fixture
def deps(tmp_path: Path) -> ExecutorDeps:
    """出：接真 ScriptRunner 的执行器依赖（run 目录另开，不与代码仓混）。"""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    return ExecutorDeps(run_dir=run_dir)


def _setup_round(
    deps: ExecutorDeps, repo: Path, round_no: int, *, op: str = "Cast"
) -> None:
    """落一轮 keep 判定所需的产物面（verdict / 轮摘要 / 选点 / 算子读数 / 配置）。

    数字取真机 0.5B 收官轮的形态（+2.73% 正收益、精度过）——断言里的 message
    片段与这份输入对应。
    """
    state = Path(deps.run_dir) / "state"
    state.mkdir(parents=True, exist_ok=True)
    (state / f"verdict-{round_no}.json").write_text(
        json.dumps(
            {
                "round_directive": {"directive": "keep"},
                "action": "continue",
                "reason": "正收益且精度保持",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    round_dir = Path(deps.run_dir) / f"round-{round_no}"
    (round_dir / "tuning" / op).mkdir(parents=True, exist_ok=True)
    (round_dir / f"round-{round_no}.json").write_text(
        json.dumps(
            {
                "e2e": {
                    "throughput_median": 246.08,
                    "gain_vs_baseline_pct": 2.73,
                    "gain_vs_last_effective_pct": 1.5,
                    "precision_pass": True,
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (round_dir / "hotspots.json").write_text(
        json.dumps(
            {"candidates": [{"op": op, "status": "selected"}, {"op": "Other"}]},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (round_dir / "tuning" / op / "perf.json").write_text(
        json.dumps({"kernel_avg_us": 572.09}),
        encoding="utf-8",
    )
    baseline = Path(deps.run_dir) / "baseline"
    baseline.mkdir(parents=True, exist_ok=True)
    (baseline / "resolved.json").write_text(
        json.dumps(
            {"vllm_ascend_root": str(repo), "model_name": "Qwen3-8B-0.5B"},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def _keep(deps: ExecutorDeps, repo: Path, round_no: int = 6, **extra):
    """入：``deps``、``repo``、``round_no``。出：``keep.execute`` 的任务结果。"""
    from test_executors import make_context

    return keep.execute(
        make_context(
            "keep.execute",
            {"round_no": round_no, "repo_dir": str(repo), **extra},
            round_no=round_no,
        ),
        deps,
    )


# ---------------------------------------------------------------- 转正


def test_keep_commits_tracked_changes_and_clears_the_dirty_gate(deps, repo):
    """转正即清脏树：op.baseline 的前置只看 modified，commit 后为空。

    真机 27B 撞停的实害反演：0.5B run 干净 CLOSE、Cast patch 以未提交改动残留，
    下一个 run 的首个 op.baseline 即被 ``status.modified`` 拦停——keep 判定同
    tick 物化后，这扇门开着过。
    """
    _setup_round(deps, repo, 6)
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    head0 = _head(repo)

    result = _keep(deps, repo)

    assert result.ok, result.error
    head1 = _head(repo)
    assert head1 != head0
    status = pt.tree_status(deps, repo)
    assert status.modified == [], "转正后 op.baseline 的脏树前置应判干净"
    kept = json.loads(
        (Path(deps.run_dir) / "state" / "kept-6.json").read_text(encoding="utf-8")
    )
    assert kept["round"] == 6
    assert kept["executed"] is True
    assert [f for f in kept["committed"][0]["files"] if f.startswith("kernel.py@")]
    assert result.metrics["committed"][str(repo)] == head1
    assert result.metrics["op"] == "Cast"
    assert result.metrics["keep_materialized"] is True


def test_the_commit_message_is_the_full_provenance_chain(deps, repo):
    """message 是 provenance 全链——手工正账（存量残留处置）走同一格式，两边
    互为 dry-run；提交身份固定可辨，树上的转正提交一眼可辨是控制面所为。"""
    _setup_round(deps, repo, 6)
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")

    assert _keep(deps, repo).ok
    message = _commit_message(repo)
    assert "tuner keep: round-6 op=Cast" in message
    assert f"run: {Path(deps.run_dir).name}" in message
    assert "model: Qwen3-8B-0.5B" in message
    assert "operator: Cast (round-6)" in message
    assert "kernel_avg_us=572.1" in message
    assert "gain_vs_baseline=+2.730%" in message
    assert "gain_vs_last_effective=+1.500%" in message
    assert "precision_pass=pass" in message
    assert "verdict: keep (state/verdict-6.json" in message
    assert "code-id: " in message
    assert "由 keep.execute 物化" in message
    author = (
        subprocess.run(
            ["git", "-C", str(repo), "log", "-1", "--format=%an"],
            check=True,
            capture_output=True,
        )
        .stdout.decode()
        .strip()
    )
    assert author == "msagent-tuner"


def test_untracked_files_are_not_committed(deps, repo):
    """``git add -u`` 只提交已跟踪改动：未跟踪是「别人的东西」——与 revert_tree
    的禁止宽扫同一条纪律，把来路不明的脏文件收进转正提交违背「只物化自己
    判定过的改动」。"""
    _setup_round(deps, repo, 6)
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    (repo / "stray.log").write_text("别人的现场\n", encoding="utf-8")

    result = _keep(deps, repo)

    assert result.ok, result.error
    names = (
        subprocess.run(
            ["git", "-C", str(repo), "show", "--name-only", "--format="],
            check=True,
            capture_output=True,
        )
        .stdout.decode()
        .split()
    )
    assert names == ["kernel.py"]
    status = pt.tree_status(deps, repo)
    assert status.untracked == ["stray.log"], "未跟踪文件原样留在现场"


# ---------------------------------------------------------------- 存活（周边前提）


def test_a_committed_keep_survives_revert_tree(deps, repo):
    """revert_tree 的 ``checkout -- .`` 只丢未提交改动——转正内容在后续轮回退
    中存活，HEAD 不动（移交刀形的前提之一，这里直接钉）。"""
    _setup_round(deps, repo, 6)
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    assert _keep(deps, repo).ok
    head1 = _head(repo)

    ok, detail = pt.revert_tree(
        deps, repo, scope=pt.SCOPE_DECLARED_MAIN, declared_root=repo
    )

    assert ok, detail
    assert _head(repo) == head1, "回退丢改动不摘提交"
    assert (
        (repo / "kernel.py").read_text(encoding="utf-8") == "def f():\n    return 2\n"
    ), "已转正的内容必须存活"


def test_generate_diff_after_keep_sees_only_fresh_changes(deps, repo):
    """generate_diff 量未提交面：转正后树回干净基线，下一轮不混已转正内容。"""
    _setup_round(deps, repo, 6)
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    assert _keep(deps, repo).ok

    clean = pt.generate_diff(deps, repo)
    assert clean.ok is False, "转正后工作树干净——干净即失败是 generate_diff 的既有语义"

    (repo / "kernel.py").write_text("def f():\n    return 3\n", encoding="utf-8")
    fresh = pt.generate_diff(deps, repo)
    assert fresh.ok
    assert "return 3" in fresh.diff
    assert "-    return 2" in fresh.diff, "diff 基面＝转正后的新 HEAD（被改的是它的内容）"
    assert "return 1" not in fresh.diff, "初始基线不混入——diff 量不到转正之前的面"


def test_mid_round_keep_survives_the_next_round_rollback(deps, repo):
    """移交刀形的语义用例：中轮 keep 提交后，下一轮 rollback 只回退本轮未提交
    改动、上一轮转正存活。

    回退目标不显式给——取生效态账本（keep.execute 第④件改写的那份）：这条链
    同时验「转正态成为回退的已知好态」。账本 diff 已收干净树指纹，回退也不
    该再报 partial_restore（改写前的旧形态账本会报——那正是第④件的实害面）。
    """
    from msagent.tuner_orchestrator.executors import rollback as rb
    from test_executors import make_context

    _setup_round(deps, repo, 6)
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    assert _keep(deps, repo).ok
    head1 = _head(repo)

    # 下一轮的新编辑（被判负收益回退的那份）
    (repo / "kernel.py").write_text("def f():\n    return 3\n", encoding="utf-8")
    result = rb.execute(
        make_context(
            "rollback.execute",
            {"repo_dir": str(repo), "restart_service": False, "verify_mode": "minimal"},
            round_no=7,
        ),
        deps,
    )

    assert result.ok, result.error
    assert result.metrics["target_commit"] == head1, "回退目标来自 keep 改写后的账本"
    assert _head(repo) == head1, "上一轮 keep 的转正提交存活"
    assert (
        (repo / "kernel.py").read_text(encoding="utf-8") == "def f():\n    return 2\n"
    ), "只回退本轮未提交改动"
    assert pt.tree_status(deps, repo).modified == []
    assert "partial_restore" not in result.metrics["steps"]
    assert (
        Path(deps.run_dir) / "state" / "kept-6.json"
    ).is_file(), "keep 的物化记录不被回退碰"


# ---------------------------------------------------------------- 生效态改写（第④件）


def test_effective_state_is_rewritten_to_the_committed_head(deps, repo):
    """commit 换新 HEAD、diff 收干净树指纹；服务与口径面照抄现有记录。

    不改写则下一轮对账把「账本记带 diff 的态 vs 实际干净树」判 rebuildable——
    一次完全不必要的错恢复。compare 正反两面对照：改写后的账本对实际观测一致，
    未改写的旧形态账本对同一观测判可重建。
    """
    from msagent.tuner_orchestrator.state.effective import compare

    _setup_round(deps, repo, 6)
    # 旧形态账本：上一轮 keep 记「commit + 工作树改动」（diff 非干净树指纹）
    head0 = _head(repo)
    EffectiveState.build(
        5,
        action="keep",
        repo=str(repo),
        commit=head0,
        diff_sha256="a" * 64,
        service_pid=123,
        port=8000,
        bench_lock={"loads": 2},
    ).write(Path(deps.run_dir))

    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    assert _keep(deps, repo).ok
    head1 = _head(repo)

    rewritten = EffectiveState.read(Path(deps.run_dir))
    assert rewritten.state_id == "effective-r006-keep"
    assert rewritten.source["commit"] == head1
    assert rewritten.source["diff_sha256"] == fingerprint_dict({"diff": ""})
    # 物化只改代码态：服务与口径面照抄现有记录
    assert rewritten.service["pid"] == 123
    assert rewritten.service["port"] == 8000
    assert rewritten.measurement["bench_lock"] == {"loads": 2}

    actual = {
        "commit": head1,
        "diff_sha256": fingerprint_dict({"diff": ""}),
        "service_pid": 123,
        "port": 8000,
        "bench_lock_sha256": fingerprint_dict({"loads": 2}),
    }
    assert compare(rewritten, actual).is_consistent
    # 对照面：同一观测喂给「不改写」的旧形态账本（diff 仍记带改动指纹）
    stale = EffectiveState.build(
        6, action="keep", repo=str(repo), commit=head1, diff_sha256="a" * 64
    )
    verdict = compare(stale, actual)
    assert not verdict.is_consistent
    assert not verdict.needs_block, "是误判可重建，不是不可判定——错恢复而非停泊"


# ---------------------------------------------------------------- 资产账本


def test_kept_ops_ledger_and_the_supersede_annotation(deps, repo):
    """正面资产账本：条目带全链读数；轮 keep 撞上账内条目覆盖的文件时旧条目
    记「被 round-N 局部取代」，条目不删。

    取代按文件名面判——同文件而内容已变正是取代发生的形态，按带指纹的全串
    比对会把它漏成不相交（本刀实现期抓出的一处，此用例钉修正后的语义）。
    """
    _setup_round(deps, repo, 6, op="Cast")
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    assert _keep(deps, repo).ok
    head1 = _head(repo)
    kept_digest = hashlib.sha256((repo / "kernel.py").read_bytes()).hexdigest()[:12]

    ledger_path = Path(deps.run_dir) / "state" / "kept_ops.json"
    entry = json.loads(ledger_path.read_text(encoding="utf-8"))["Cast"]
    assert entry["round"] == 6
    assert entry["commit"] == head1
    assert entry["repo"] == str(repo)
    assert entry["op_reading_us"] == 572.09
    assert entry["e2e_gain_vs_baseline_pct"] == 2.73
    assert entry["precision_pass"] is True
    assert entry["files"] == [f"kernel.py@{kept_digest}"]
    assert entry["verdict_ref"] == "state/verdict-6.json"
    assert entry["code_id"]

    # 下一轮换算子、改动撞上同一文件：旧条目记局部取代，条目不删
    _setup_round(deps, repo, 7, op="MatMulV2")
    (repo / "kernel.py").write_text("def f():\n    return 3\n", encoding="utf-8")
    assert _keep(deps, repo, round_no=7).ok

    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert set(ledger) == {"Cast", "MatMulV2"}, "旧条目不删"
    assert ledger["Cast"]["superseded_by_round"] == 7
    assert ledger["Cast"]["superseded_overlap"] == ["kernel.py"]
    assert ledger["MatMulV2"]["round"] == 7


# ---------------------------------------------------------------- 幂等与拒收


def test_rerun_keeps_the_first_commit_and_closes_by_record(deps, repo):
    """幂等重跑按首跑记录收口：不重复 commit、不重写记录。

    重跑的入口是失败重派或手术后 resume——此时树已干净，首跑记录就是全部事实。
    """
    _setup_round(deps, repo, 6)
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")
    assert _keep(deps, repo).ok
    head1 = _head(repo)

    again = _keep(deps, repo)

    assert again.ok, again.error
    assert "idempotent" in again.metrics["steps"]
    assert _head(repo) == head1


def test_a_redispatch_completes_steps_interrupted_after_the_marker(deps, repo, monkeypatch):
    """首跑在占位标记落盘后被异常打穿（第三/四步缺席）——重派命中幂等入口
    时按 committed 明细校验并补齐、翻真，不留「半账」。

    打穿窗口的实害：生效态账本停在转正前的旧记录上，下一轮对账把「账本记带
    diff 的态 vs 实际干净树」误判 rebuildable——恰是第四件要防的错在它自己的
    失败窗口内复发。补齐后账本与生效态必须与一次跑完同形，且占位翻真——
    迁移门自此才放行。
    """
    _setup_round(deps, repo, 6)
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")

    def punched(*args, **kwargs):
        raise OSError("simulated punch-through after the marker")

    monkeypatch.setattr(keep, "_append_kept_ops", punched)
    with pytest.raises(OSError):
        _keep(deps, repo)
    monkeypatch.undo()
    head1 = _head(repo)
    state_dir = Path(deps.run_dir) / "state"
    assert (state_dir / "kept-6.json").is_file(), "占位先落——重派的补齐输入"
    assert (
        json.loads((state_dir / "kept-6.json").read_text(encoding="utf-8"))["executed"]
        is False
    ), "两阶段：打穿窗口内迁移门读到的必须是假"
    assert not (state_dir / "kept_ops.json").exists()
    assert not (state_dir / "effective_state.json").exists()

    resumed = _keep(deps, repo)

    assert resumed.ok, resumed.error
    assert "resumed" in resumed.metrics["steps"]
    assert resumed.metrics["committed"][str(repo)] == head1
    assert _head(repo) == head1, "补齐不重跑 commit"
    ledger = json.loads((state_dir / "kept_ops.json").read_text(encoding="utf-8"))
    assert ledger["Cast"]["round"] == 6
    effective = EffectiveState.read(Path(deps.run_dir))
    assert effective.state_id == "effective-r006-keep"
    assert effective.source["commit"] == head1
    assert (
        json.loads((state_dir / "kept-6.json").read_text(encoding="utf-8"))["executed"]
        is True
    ), "补齐毕翻真"


def test_a_resume_refuses_when_the_tree_moved_after_the_interruption(deps, repo, monkeypatch):
    """补齐窗口的防御：树在物化中断后被外部动过（HEAD 离开转正记录）——
    拒收交人工，别把陈旧指针写进生效态。"""
    _setup_round(deps, repo, 6)
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")

    def punched(*args, **kwargs):
        raise OSError("simulated punch-through after the marker")

    monkeypatch.setattr(keep, "_append_kept_ops", punched)
    with pytest.raises(OSError):
        _keep(deps, repo)
    monkeypatch.undo()

    # 中断后树被外部动：一笔手工提交把 HEAD 推离转正记录
    (repo / "kernel.py").write_text("def f():\n    return 9\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "external change during the interruption")

    resumed = _keep(deps, repo)

    assert not resumed.ok
    assert resumed.error_class == ERROR_ENVIRONMENT
    assert "已离开转正记录" in resumed.error
    state_dir = Path(deps.run_dir) / "state"
    assert not (state_dir / "kept_ops.json").exists()
    assert not (state_dir / "effective_state.json").exists()
    assert (
        json.loads((state_dir / "kept-6.json").read_text(encoding="utf-8"))["executed"]
        is False
    ), "拒收不翻真——占位留在场，现场原形态交人工"


def test_a_resume_refuses_a_marker_without_committed_details(deps, repo):
    """标记在而 committed 明细缺失——记录不完整无从校验补齐，如实报错交
    人工，不按「标记在」静默收口。"""
    _setup_round(deps, repo, 6)
    (Path(deps.run_dir) / "state" / "kept-6.json").write_text(
        json.dumps({"round": 6, "executed": True}), encoding="utf-8"
    )

    result = _keep(deps, repo)

    assert not result.ok
    assert result.error_class == ERROR_ENVIRONMENT
    assert "committed 明细" in result.error
    assert not (Path(deps.run_dir) / "state" / "kept_ops.json").exists()


def test_a_resume_refuses_committed_details_without_file_digests(deps, repo):
    """committed 明细带 tree/head 而缺 files 指纹——账本补齐（文件名面交集
    检查）要用它，半构造记录无从补账，判形拒收不猜。"""
    _setup_round(deps, repo, 6)
    (Path(deps.run_dir) / "state" / "kept-6.json").write_text(
        json.dumps(
            {
                "round": 6,
                "executed": True,
                "committed": [{"tree": str(repo), "head": "0" * 40}],
            }
        ),
        encoding="utf-8",
    )

    result = _keep(deps, repo)

    assert not result.ok
    assert result.error_class == ERROR_ENVIRONMENT
    assert "committed 明细" in result.error


def test_a_redispatch_completes_after_an_interruption_before_the_flag_flip(
    deps, repo, monkeypatch
):
    """第四步（生效态改写）被打穿——账本已落、占位在场，重派补齐生效态并
    翻真；账本同键替换天然幂等，补齐后与一次跑完同形。"""
    _setup_round(deps, repo, 6)
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")

    def punched(*args, **kwargs):
        raise OSError("simulated punch-through before the flag flip")

    monkeypatch.setattr(keep, "_rewrite_effective_state", punched)
    with pytest.raises(OSError):
        _keep(deps, repo)
    monkeypatch.undo()
    head1 = _head(repo)
    state_dir = Path(deps.run_dir) / "state"
    assert (
        json.loads((state_dir / "kept-6.json").read_text(encoding="utf-8"))["executed"]
        is False
    )
    assert (state_dir / "kept_ops.json").is_file(), "账本先于生效态落盘"
    assert not (state_dir / "effective_state.json").exists()

    resumed = _keep(deps, repo)

    assert resumed.ok, resumed.error
    assert "resumed" in resumed.metrics["steps"]
    assert _head(repo) == head1
    ledger = json.loads((state_dir / "kept_ops.json").read_text(encoding="utf-8"))
    assert ledger["Cast"]["round"] == 6
    effective = EffectiveState.read(Path(deps.run_dir))
    assert effective.state_id == "effective-r006-keep"
    assert effective.source["commit"] == head1
    assert (
        json.loads((state_dir / "kept-6.json").read_text(encoding="utf-8"))["executed"]
        is True
    )


def test_a_redispatch_only_flips_the_flag_when_the_rest_is_in_place(
    deps, repo, monkeypatch
):
    """翻真这一步本身被打穿——账本与生效态已齐、只欠真值键：重派不得重做
    任何一步，只补翻真即收口。"""
    _setup_round(deps, repo, 6)
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")

    def punched(*args, **kwargs):
        raise OSError("simulated punch-through at the flag flip")

    monkeypatch.setattr(keep, "_mark_executed", punched)
    with pytest.raises(OSError):
        _keep(deps, repo)
    monkeypatch.undo()
    head1 = _head(repo)
    state_dir = Path(deps.run_dir) / "state"
    assert (
        json.loads((state_dir / "kept-6.json").read_text(encoding="utf-8"))["executed"]
        is False
    )
    ledger_before = (state_dir / "kept_ops.json").read_text(encoding="utf-8")
    eff_before = (state_dir / "effective_state.json").read_text(encoding="utf-8")

    resumed = _keep(deps, repo)

    assert resumed.ok, resumed.error
    assert "resumed" in resumed.metrics["steps"]
    assert "只差标记翻真" in resumed.metrics["steps"]["resumed"]
    assert _head(repo) == head1
    assert (state_dir / "kept_ops.json").read_text(encoding="utf-8") == ledger_before
    assert (state_dir / "effective_state.json").read_text(encoding="utf-8") == eff_before
    assert (
        json.loads((state_dir / "kept-6.json").read_text(encoding="utf-8"))["executed"]
        is True
    )


def test_a_resume_refuses_a_placeholder_against_a_later_effective_state(deps, repo):
    """占位记录与更晚轮次的生效态并存＝轮次史与记录矛盾（更晚轮次以本轮
    翻真为先决）——如实报错交人工，不走补齐：补齐会把更晚的生效态倒写回
    本轮，静默抹掉一轮进展。"""
    _setup_round(deps, repo, 6)
    (Path(deps.run_dir) / "state" / "kept-6.json").write_text(
        json.dumps(
            {
                "round": 6,
                "executed": False,
                "committed": [
                    {"tree": str(repo), "head": "0" * 40, "files": ["kernel.py@abc"]}
                ],
            }
        ),
        encoding="utf-8",
    )
    EffectiveState.build(7, action="keep", repo=str(repo), commit="f" * 40).write(
        Path(deps.run_dir)
    )

    result = _keep(deps, repo)

    assert not result.ok
    assert result.error_class == ERROR_ENVIRONMENT
    assert "必有一方被外部改过" in result.error


def test_refuses_without_a_verdict(deps, repo):
    """物化的是判定结论：结论不在场不物化（先让 decide.evaluate 落盘后重提）。"""
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")

    result = _keep(deps, repo)

    assert not result.ok
    assert result.error_class == ERROR_CONTRACT
    assert "verdict-6.json" in result.error
    assert not (Path(deps.run_dir) / "state" / "kept-6.json").exists()
    # 拒收不动树：改动以原形态留在现场排障
    assert pt.tree_status(deps, repo).modified == ["kernel.py"]


def test_refuses_a_non_keep_directive(deps, repo):
    """verdict 裁 rollback 时拒收：keep.execute 只物化 keep 判定。"""
    _setup_round(deps, repo, 6)
    (Path(deps.run_dir) / "state" / "verdict-6.json").write_text(
        json.dumps({"round_directive": {"directive": "rollback"}, "action": "continue"}),
        encoding="utf-8",
    )
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")

    result = _keep(deps, repo)

    assert not result.ok
    assert result.error_class == ERROR_CONTRACT
    assert "非 keep" in result.error
    assert pt.tree_status(deps, repo).modified == ["kernel.py"]


def test_refuses_when_the_kept_changes_are_already_gone(deps, repo):
    """verdict 裁 keep 而各树都干净且无本轮物化记录——如实报环境问题交人工。

    静默落一个「物化完成」会把「改动去了哪里」变成没人能答的问题。
    """
    _setup_round(deps, repo, 6)

    result = _keep(deps, repo)

    assert not result.ok
    assert result.error_class == ERROR_ENVIRONMENT
    assert "不在树上" in result.error
    assert not (Path(deps.run_dir) / "state" / "kept-6.json").exists()


def test_refuses_without_a_round_number(deps, repo):
    """缺轮号无法定位判定与产物——本动作用轮号键住 verdict 与 kept 两份文件。"""
    _setup_round(deps, repo, 6)
    (repo / "kernel.py").write_text("def f():\n    return 2\n", encoding="utf-8")

    result = _keep(deps, repo, round_no=0)

    assert not result.ok
    assert result.error_class == ERROR_CONTRACT
    assert "缺轮号" in result.error


# ---------------------------------------------------------------- 迁移门（DE-4）


def test_decide_waits_for_materialization_on_both_exits():
    """物化未毕不迁移——continue 与 stop_* 两条出口都要等。

    账面已 keep（甚至已到终局）而树还挂着未提交改动的形态，不放进下一轮
    也不放进 CLOSE。
    """
    waiting = {
        "phase": pm.DECIDE,
        "round_no": 6,
        "run_dir_exists": True,
        "verdict_action": "continue",
        "verdict_directive": "keep",
    }
    assert decide_next_phase(waiting) is None
    stopping = dict(waiting, verdict_action="stop_goal_reached")
    assert decide_next_phase(stopping) is None

    # 物化毕：门只管「等不等」，路由照旧——continue 走下一轮（重测边）、stop 走终局
    assert decide_next_phase(dict(waiting, keep_materialized=True)).target == pm.E_PRIME_REPROFILE
    assert decide_next_phase(dict(stopping, keep_materialized=True)).target == pm.CLOSE


def test_the_gate_is_inert_for_other_directives():
    """非 keep 判定不拦——门是 keep 物化的前置，不是新的路由条件。"""
    inputs = {
        "phase": pm.DECIDE,
        "round_no": 6,
        "run_dir_exists": True,
        "verdict_action": "rollback_then_continue",
        "verdict_directive": "rollback",
    }
    assert decide_next_phase(inputs).target == pm.ROLLBACK


def test_freeze_reads_materialization_from_the_artifact(tmp_path):
    """``keep_materialized`` 由冻结从 ``state/kept-N.json`` 读出（与 rollback-N
    同形的产出方接线）——replay 可离线复算这次路由。"""
    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)

    bare = freeze_predicate_inputs(run_dir, pm.DECIDE, 6)
    assert bare["keep_state_present"] is False
    assert "keep_materialized" not in bare

    # 两阶段：占位（executed=false）注入假——物化在途，迁移门照拦；翻真后
    # 才注入真。门放行的是「物化完成」，不是「物化开跑」
    (run_dir / "state" / "kept-6.json").write_text(
        json.dumps({"round": 6, "executed": False}), encoding="utf-8"
    )
    placeholder = freeze_predicate_inputs(run_dir, pm.DECIDE, 6)
    assert placeholder["keep_state_present"] is True
    assert placeholder["keep_materialized"] is False

    (run_dir / "state" / "kept-6.json").write_text(
        json.dumps({"round": 6, "executed": True}), encoding="utf-8"
    )
    inputs = freeze_predicate_inputs(run_dir, pm.DECIDE, 6)
    assert inputs["keep_state_present"] is True
    assert inputs["keep_materialized"] is True


# ---------------------------------------------------------------- 规划器派发


def _decide_context(
    tmp_path: Path, repo: Path, inputs: dict, done_kinds: tuple[str, ...] = ()
):
    """出：``(store, DECIDE 第 6 轮规划上下文)``；``done_kinds`` 各落一条成功行。"""
    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True, exist_ok=True)
    store = StateStore(run_dir, "tuner-demo")
    store.create_run(model="demo")
    for kind in done_kinds:
        store.insert_task(
            {
                "task_id": f"{kind}-1",
                "kind": kind,
                "phase": pm.DECIDE,
                "round_no": 6,
                "params": {},
                "state": "succeeded",
                "created_at": "t",
            }
        )
    context = handlers.PlanContext(
        store,
        phase=pm.DECIDE,
        round_no=6,
        inputs=inputs,
        resolved={"vllm_ascend_root": str(repo)},
    )
    return store, context


def test_the_planner_dispatches_materialization_after_the_verdict(tmp_path, repo):
    """判定裁 keep、decide.evaluate 已成 → 派 keep.execute（迁移门的前置任务），
    恢复面与回退同口径（resolved 两树都给）。"""
    store, context = _decide_context(
        tmp_path,
        repo,
        inputs={"verdict_directive": "keep"},
        done_kinds=("decide.evaluate",),
    )
    tasks = handlers.plan_tasks(context)
    store.close()
    assert [t.kind for t in tasks] == ["keep.execute"]
    assert tasks[0].params["round_no"] == 6
    assert tasks[0].params["repo_dir"] == [str(repo)]
    assert "state_write" in tasks[0].side_effects


def test_the_planner_does_not_redispatch_after_materialization(tmp_path, repo):
    """物化已有成功行 → 本阶段无可派之事，交出口谓词放行。"""
    store, context = _decide_context(
        tmp_path,
        repo,
        inputs={"verdict_directive": "keep"},
        done_kinds=("decide.evaluate", "keep.execute"),
    )
    assert handlers.plan_tasks(context) == []
    store.close()


def test_the_planner_skips_materialization_for_other_directives(tmp_path, repo):
    """verdict 裁 rollback 不派 keep.execute——物化只在 keep 判定时发生。"""
    store, context = _decide_context(
        tmp_path,
        repo,
        inputs={"verdict_directive": "rollback"},
        done_kinds=("decide.evaluate",),
    )
    assert handlers.plan_tasks(context) == []
    store.close()
