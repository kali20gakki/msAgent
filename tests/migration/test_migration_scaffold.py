"""读时迁移链的测试（v7 S0-4 基架 + S3f 首迁移 + S4a-5 第二迁移，§4.2 家法逐条）。

分层：

- **probe 面**（``read_format_version``）：无戳＝0 / 有戳读数 / 坏戳响亮 /
  布尔版本溜不进整数检查；
- **走链面·骨架**（``migrate_run_dir``，假链）：家法 ② 记账三件套（备份/
  新戳/事件）；家法 ④ 拒新读先判后走（一次都不动）；幂等（先备后改 +
  transform 幂等约束的断点续跑语义）；链缺口拒绝；**已到位盘零写副作用**
  （重开 N 次也不落一个字节——宪法 #6「不影响生产」的机器面）；
- **走链面·真实链 v0→1**（S3f，``hotspots-shared-location``）：最高轮件搬
  run 级共享位、旧轮原样留档、在场守卫（共享位有件绝不覆盖）、空盘只落戳、
  幂等重走零写；契约钉（迁移触碰面/目标位 ↔ executors.distill 字面量）；
- **走链面·真实链 v1→2**（S4a-5，``phase-dual-layer``）：phase.json 单层→
  双层补键（顶层＋history 逐条，旧键全保留）、无件只落戳、已双层幂等零写、
  坏件/表外相位响亮（戳不前进、原件完好）、history 表外 ``to`` 存档容忍；
  契约钉（**v1 纪元冻结词表 ↔ phases.model 活表**——S4b 换词表时的漂移门）；
- **store 挂载面**（S3f 起装载点即走链）：开库即迁移＋迁移事件落本 run
  事件流；再开零动作；更新盘在装载面熔断（NewerFormatError 向上传播）；
- **语料面**（家法 ③）：每个 active 语料走真实链——**证据面逐字节不变**，
  唯一新面＝版本戳＋（旧位有中性件的蒸馏件）v0 搬移面（最高轮搬共享位＋
  先备后改，对照物 sha256 逐字节等同）＋（有 phase.json 的）v1 双层补键面
  （先备后改、旧键值不动、外/内键按冻结词表落）。后续迁移落位时逐件登记
  各自的「不变式」用例（v2 op_state 词表……）。

走链骨架用例用假链（monkeypatch ``MIGRATIONS`` / ``FORMAT_VERSION``）：骨架的
记账纪律不依赖链上有几行——真实迁移逐个落位后假链用例原样守骨架，真实
迁移的语义由真实链用例自己钉。
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

import pytest

from corpus_registry import active_fixtures, assert_registry_consistent
from msagent.tuner_orchestrator.state import migration
from msagent.tuner_orchestrator.state.store import StateStore

STAMP = Path("state") / "format_version.json"


# ---------------------------------------------------------------- probe 面


def _stamp(run_dir: Path, version: int, name: str = "x") -> None:
    path = run_dir / STAMP
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"version": version, "name": name}), encoding="utf-8"
    )


def test_probe_missing_stamp_is_v0(tmp_path):
    """无戳＝v0：迁移纪元前的全部存量 run，probe 零区别对待。"""
    assert migration.read_format_version(tmp_path) == 0


def test_probe_missing_dir_is_v0(tmp_path):
    """目录不存在＝无戳同判（新 run 创建路径的时序里 probe 先于任何落盘）。"""
    assert migration.read_format_version(tmp_path / "nope") == 0


def test_probe_reads_stamped_version(tmp_path):
    _stamp(tmp_path, 3, "three")
    assert migration.read_format_version(tmp_path) == 3


@pytest.mark.parametrize(
    "raw",
    [
        "not json",
        "[]",
        "{}",
        '{"version": "1"}',
        '{"version": true}',
        '{"name": "no-version-key"}',
    ],
)
def test_probe_malformed_stamp_is_loud(tmp_path, raw):
    """家法 ④ 另一半：戳坏＝就地熔断，绝不猜（猜错方向比拒绝更贵）。"""
    (tmp_path / "state").mkdir(parents=True)
    (tmp_path / STAMP).write_text(raw, encoding="utf-8")
    with pytest.raises(migration.FormatStampError):
        migration.read_format_version(tmp_path)


def test_probe_never_writes(tmp_path):
    """probe 只读：空目录上 probe 后，目录必须仍然是空的。"""
    migration.read_format_version(tmp_path)
    assert list(tmp_path.rglob("*")) == []


# ---------------------------------------------------------------- 走链面


def _lp(path: Path | str) -> str:
    """长路径前缀面（Windows）：``\\\\?\\`` 前缀对任意绝对路径合法、root 无条件
    加、派生路径随 join 保有。语料深树（msopprof/rebuild-opp 成员名实测到
    232 字符）不加前缀时 shutil.copytree/os.scandir 在 MAX_PATH 外当场
    WinError 206。非 Windows 原样返回。"""
    text = str(path)
    if os.name != "nt":
        return text
    if not text.startswith("\\\\?\\"):
        return "\\\\?\\" + os.path.abspath(text)
    return text


def _snapshot(run_dir: Path) -> dict[str, tuple[int, str]]:
    """盘面快照：相对路径 → (大小, sha256)（零写副作用的断言面，走链前后
    对比）。真语料级适配（S0-1 入库后）两件：

    - **哈希代驻留**：语料 GB 级、文件数万级，内容驻内存的双快照会把测试
      进程撑爆；sha256 保住「一个字节」语义，RAM 归 O(文件数)。
    - **长路径 walk**：``rglob`` 在 MAX_PATH 外的深树上不可用——walk 一律走
      :func:`_lp` 前缀，相对键在 walk 中自持（os.path.relpath 对 ``\\\\?\\``
      前缀路径不可靠）。
    """
    if not run_dir.exists():
        return {}
    out: dict[str, tuple[int, str]] = {}
    stack: list[tuple[Path, str]] = [(run_dir, "")]
    while stack:
        current, prefix = stack.pop()
        with os.scandir(_lp(current)) as entries:
            for entry in entries:
                rel = f"{prefix}{entry.name}"
                child = current / entry.name
                if entry.is_dir(follow_symlinks=False):
                    stack.append((child, rel + "/"))
                elif entry.is_file(follow_symlinks=False):
                    digest = hashlib.sha256()
                    size = 0
                    with open(_lp(child), "rb") as handle:
                        for chunk in iter(lambda: handle.read(1 << 20), b""):
                            digest.update(chunk)
                            size += len(chunk)
                    out[rel] = (size, digest.hexdigest())
    return out


def test_current_version_disk_is_never_rewritten(tmp_path):
    """已到位的盘（戳＝FORMAT_VERSION）再走链＝零写副作用（真实链面，宪法
    #6「不影响生产」的机器面）：迁移后的 run 重开 N 次也不落一个字节。"""
    _stamp(tmp_path, migration.FORMAT_VERSION, "current")
    (tmp_path / "round-1").mkdir()
    (tmp_path / "round-1" / "hotspots.json").write_text("{}", encoding="utf-8")
    before = _snapshot(tmp_path)
    assert migration.migrate_run_dir(tmp_path) == migration.FORMAT_VERSION
    assert _snapshot(tmp_path) == before


def test_newer_format_is_refused_before_any_touch(tmp_path, monkeypatch):
    """家法 ④：更新盘先判后走——盘面一个字节都不动。"""
    monkeypatch.setattr(migration, "FORMAT_VERSION", 1)
    (tmp_path / "state").mkdir(parents=True)
    (tmp_path / "state" / "phase.json").write_text("{}", encoding="utf-8")
    _stamp(tmp_path, 2, "from-the-future")
    before = _snapshot(tmp_path)
    with pytest.raises(migration.NewerFormatError):
        migration.migrate_run_dir(tmp_path)
    assert _snapshot(tmp_path) == before


def _fake_chain(monkeypatch, target_version: int, versions_and_names):
    """假链：``versions_and_names`` 是 ``[(起始版本, 名字), ...]``。变换＝
    把 ``touched.txt`` 原样重写（真实迁移的「触碰过的文件」面）并回报一个
    可记账键；记账断言（备份/戳/事件）不依赖变换改什么。"""
    def transform(run_dir: Path) -> dict:
        marker = run_dir / "touched.txt"
        marker.write_text(
            marker.read_text(encoding="utf-8") if marker.exists() else "",
            encoding="utf-8",
        )
        return {"touched": True}

    migrations = tuple(
        migration.FormatMigration(
            version=version,
            name=name,
            touches=("touched.txt",),
            transform=transform,
        )
        for version, name in versions_and_names
    )
    monkeypatch.setattr(migration, "MIGRATIONS", migrations)
    monkeypatch.setattr(migration, "FORMAT_VERSION", target_version)


def test_chain_walk_accounts_and_backs_up(tmp_path, monkeypatch):
    """家法 ①②：走链逐级前进 + 三件套记账（备份/新戳/事件）。"""
    _fake_chain(monkeypatch, 2, [(0, "first"), (1, "second")])
    _stamp(tmp_path, 0, "epoch-start")
    (tmp_path / "touched.txt").write_text("payload", encoding="utf-8")
    events: list[tuple[str, dict]] = []

    def on_event(event_type, payload):
        events.append((event_type, payload))

    result = migration.migrate_run_dir(tmp_path, on_event=on_event)

    assert result == 2
    # 新戳到位（走完链的判定面）
    assert migration.read_format_version(tmp_path) == 2
    # 事件：逐级各一笔，from/to 连续、名字对上
    assert [event_type for event_type, _ in events] == [migration.MIGRATION_EVENT] * 2
    assert [payload["from_version"] for _, payload in events] == [0, 1]
    assert [payload["to_version"] for _, payload in events] == [1, 2]
    assert [payload["name"] for _, payload in events] == ["first", "second"]
    # 备份：原件拷进两级各自己的备份目录、内容保真
    backup0 = tmp_path / migration.backup_rel_dir(
        next(m for m in migration.MIGRATIONS if m.version == 0)
    )
    assert (backup0 / "touched.txt").read_text(encoding="utf-8") == "payload"
    # 备份目录相对路径（事件里记账的是 run 内相对位置）
    assert events[0][1]["backup"].startswith("state/migration_backup/v0-first")


def test_chain_rerun_on_stamped_disk_is_noop(tmp_path, monkeypatch):
    """幂等：走完链的盘再走＝零动作（链上无待走级，不写任何字节）。"""
    _fake_chain(monkeypatch, 1, [(0, "only")])
    _stamp(tmp_path, 1, "only")
    (tmp_path / "touched.txt").write_text("payload", encoding="utf-8")
    before = _snapshot(tmp_path)
    assert migration.migrate_run_dir(tmp_path) == 1
    assert _snapshot(tmp_path) == before


def test_chain_gap_is_refused_loudly(tmp_path, monkeypatch):
    """家法 ①：迁移链必须连续——缺口级盘面不可放行（跳级＝未测路径）。"""
    _fake_chain(monkeypatch, 2, [(1, "only-v1")])  # 0→? 缺口
    _stamp(tmp_path, 0, "gap-below")
    with pytest.raises(migration.FormatStampError):
        migration.migrate_run_dir(tmp_path)


def test_chain_untouched_files_not_backed_up(tmp_path, monkeypatch):
    """备份只按 ``touches`` 清单：没被触碰的文件不进备份（备份面＝触碰面）。"""
    _fake_chain(monkeypatch, 1, [(0, "only")])
    _stamp(tmp_path, 0, "epoch")
    (tmp_path / "touched.txt").write_text("in-list", encoding="utf-8")
    (tmp_path / "elsewhere.json").write_text("not-in-list", encoding="utf-8")
    migration.migrate_run_dir(tmp_path)
    backup_root = tmp_path / "state" / "migration_backup"
    backed = {str(p.relative_to(backup_root)).replace("\\", "/") for p in backup_root.rglob("*") if p.is_file()}
    assert backed == {"v0-only/touched.txt"}


# ------------------------------------------------- 走链面·真实链（S3f v0→1）


def _legacy_neutral(run_dir: Path, round_no: int, op: str) -> None:
    """出：run_dir 上摆一份 v0 形态的轮私有中性文件（S3b 落盘位）。内容过
    词表门——迁移搬的是证据件，搬完还要能被读侧认。"""
    target = run_dir / f"round-{round_no}" / "hotspots_neutral.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    composed = {
        "mode": "lightweight",
        "top_n": [{"name": op, "score_pct": 40.0, "evidence": ["hotspots.json"]}],
        "notes": [],
        "stack_fingerprint": {"round_no": round_no},
    }
    target.write_text(json.dumps(composed, ensure_ascii=False), encoding="utf-8")


def test_v0_walk_moves_the_highest_round_to_the_shared_seat(tmp_path):
    """S3f 变换主面：最高轮件搬 run 级共享位（共享位持有一份现行先验）、
    旧轮件原样留档（旧轮证据不因迁移消失）、先备后改（三个旧位件全有对照
    物）、事件记账 from/to/搬运明细。"""
    _legacy_neutral(tmp_path, 1, "RoundOneOp")
    _legacy_neutral(tmp_path, 3, "RoundThreeOp")
    _legacy_neutral(tmp_path, 2, "RoundTwoOp")
    events: list[tuple[str, dict]] = []
    result = migration.migrate_run_dir(
        tmp_path, on_event=lambda t, p: events.append((t, p))
    )

    assert result == migration.FORMAT_VERSION
    shared = tmp_path / "hotspots_neutral.json"
    assert shared.is_file(), "共享位就绪（目标位＝executors.distill 的共享位常量）"
    stored = json.loads(shared.read_text(encoding="utf-8"))
    assert stored["top_n"][0]["name"] == "RoundThreeOp", "最高轮件＝现行先验"
    assert (tmp_path / "round-1" / "hotspots_neutral.json").is_file(), "旧轮留档"
    assert (tmp_path / "round-2" / "hotspots_neutral.json").is_file(), "旧轮留档"
    assert not (tmp_path / "round-3" / "hotspots_neutral.json").exists(), "只搬最高轮"
    # 备份：触碰面全量先备后改（搬移是 move，原件对照物只在备份里）
    backup = tmp_path / "state" / "migration_backup" / "v0-hotspots-shared-location"
    for rel in (
        "round-1/hotspots_neutral.json",
        "round-2/hotspots_neutral.json",
        "round-3/hotspots_neutral.json",
    ):
        assert (backup / rel).is_file(), f"先备后改：{rel}"
    # 记账：事件带 from/to/名字/备份位置/搬运明细（v0 起走＝链上每级各一笔；
    # 本靶盘无 state/phase.json，phase.json 两级都只落戳）
    assert [t for t, _ in events] == [migration.MIGRATION_EVENT] * len(
        migration.MIGRATIONS
    )
    payload = events[0][1]
    assert payload["from_version"] == 0
    assert payload["to_version"] == 1
    assert payload["name"] == "hotspots-shared-location"
    assert payload["backup"] == "state/migration_backup/v0-hotspots-shared-location"
    assert payload["moved"] == {
        "from": "round-3/hotspots_neutral.json",
        "to": "hotspots_neutral.json",
        "round": 3,
    }
    assert events[1][1]["from_version"] == 1
    assert events[1][1]["to_version"] == 2
    assert events[1][1]["name"] == "phase-dual-layer"
    assert events[1][1]["phase_json"] is False
    assert events[2][1]["from_version"] == 2
    assert events[2][1]["to_version"] == migration.FORMAT_VERSION
    assert events[2][1]["name"] == "phase-word-rekey"
    assert events[2][1]["phase_json"] is False


def test_v0_walk_with_shared_present_moves_nothing(tmp_path):
    """在场守卫：run 级已有件（已迁移过／新代码已直写共享位）绝不搬绝不
    覆盖——迁移不裁「哪份先验作数」，在场证据优先（幂等的另一半）。"""
    _legacy_neutral(tmp_path, 2, "LegacyOp")
    shared = tmp_path / "hotspots_neutral.json"
    shared.write_text(
        json.dumps({"mode": "full", "top_n": [], "notes": []}), encoding="utf-8"
    )
    before_shared = shared.read_bytes()
    before_legacy = (tmp_path / "round-2" / "hotspots_neutral.json").read_bytes()

    events: list[tuple[str, dict]] = []
    assert migration.migrate_run_dir(
        tmp_path, on_event=lambda t, p: events.append((t, p))
    ) == migration.FORMAT_VERSION

    assert shared.read_bytes() == before_shared, "在场证据不被迁移覆盖"
    assert (
        tmp_path / "round-2" / "hotspots_neutral.json"
    ).read_bytes() == before_legacy, "旧位件原样留档"
    assert events[0][1]["moved"] is None
    assert events[0][1]["shared_present"] is True


def test_v0_walk_on_empty_disk_stamps_only(tmp_path):
    """空盘（无任何旧位件）＝合法输入：只落戳不搬件——迁移纪元里新建的 run
    首开即走此分支（新代码直写共享位，旧位天生为空）。"""
    events: list[tuple[str, dict]] = []
    assert migration.migrate_run_dir(
        tmp_path, on_event=lambda t, p: events.append((t, p))
    ) == migration.FORMAT_VERSION
    assert migration.read_format_version(tmp_path) == migration.FORMAT_VERSION
    assert not (tmp_path / "hotspots_neutral.json").exists()
    assert events[0][1]["moved"] is None
    assert events[0][1]["shared_present"] is False
    # 第二级同判：空盘上 phase-dual-layer 也只落戳（无 phase.json＝合法输入）
    assert events[1][1]["name"] == "phase-dual-layer"
    assert events[1][1]["phase_json"] is False


def test_migrated_disk_rerun_writes_nothing(tmp_path):
    """断点续跑安全（真实链幂等面）：走完链的盘再走＝零写副作用——中途断在
    「已搬未落戳」的 run 重跑不重复搬（在场守卫）也不重复记账（已到位零动作）。"""
    _legacy_neutral(tmp_path, 1, "Op")
    assert migration.migrate_run_dir(tmp_path) == migration.FORMAT_VERSION
    before = _snapshot(tmp_path)
    assert migration.migrate_run_dir(tmp_path) == migration.FORMAT_VERSION
    assert _snapshot(tmp_path) == before


def test_historical_hotspot_migration_paths_are_fixed():
    """历史迁移保留旧路径，不依赖已退役的热点执行器。"""
    entry = next(m for m in migration.MIGRATIONS if m.version == 0)
    assert entry.name == "hotspots-shared-location"
    assert entry.touches == ("round-*/hotspots_neutral.json",)
    assert migration._NEUTRAL_SHARED_NAME == "hotspots_neutral.json"  # noqa: SLF001


# ---------------------------------------- 走链面·真实链（S4a-5 v1→2）


def _v1_phase_file(
    run_dir: Path,
    phase: str = "OPERATOR_TUNING",
    history: list[dict] | None = None,
) -> Path:
    """出：run_dir 上摆一份 v1 形态的单层 phase.json（S4a-5 前的写侧面）。

    键集取自真机档（from/from_letter/to/to_letter/reason/round_no/
    entered_at/gate_results），history 缺省给一条跨外层边（DECIDE→PROFILE）
    ＋一条 KERNEL 内边，双层补键面两条都咬得到。
    """
    if history is None:
        history = [
            {
                "from": "DECIDE",
                "from_letter": "D",
                "to": "PROFILE",
                "to_letter": "P",
                "reason": "keep_continue",
                "round_no": 2,
                "entered_at": "2026-11-01T00:00:00+00:00",
                "gate_results": {},
            },
            {
                "from": "ATTRIBUTION",
                "from_letter": "A",
                "to": "OPERATOR_TUNING",
                "to_letter": "O",
                "reason": "candidate_selected",
                "round_no": 3,
                "entered_at": "2026-11-01T01:00:00+00:00",
                "gate_results": {},
            },
        ]
    path = run_dir / "state" / "phase.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "phase": phase,
                "round_no": 3,
                "entered_at": "2026-11-01T01:00:00+00:00",
                "history": history,
                "blocked_from": None,
                "blocked_reason": None,
                "blocked_detail": {},
                "stop_reason": None,
                "macro_cycle": 0,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def _phase_migration() -> migration.FormatMigration:
    return next(m for m in migration.MIGRATIONS if m.version == 1)


def test_v1_walk_keys_phase_json_dual_layer(tmp_path, monkeypatch):
    """S4a-5 主面：v1 戳的单层 phase.json 走链＝顶层＋history 逐条补
    ``outer``/``inner``（迁入相位的分层分解）、**旧键全保留值不动**、
    先备后改（备份件与走链前原件逐字节等同）、事件记账带词表回报。
    链隔离：戳 1 走到 2——换词迁移（v2→3）另立单元面，组合面由语料级
    走链测试钉。"""
    monkeypatch.setattr(migration, "FORMAT_VERSION", 2)
    path = _v1_phase_file(tmp_path)
    original = path.read_bytes()
    events: list[tuple[str, dict]] = []

    assert migration.migrate_run_dir(
        tmp_path, on_event=lambda t, p: events.append((t, p))
    ) == 2

    stored = json.loads(path.read_text(encoding="utf-8"))
    assert stored["phase"] == "OPERATOR_TUNING", "全名键不动（旧读方照用）"
    assert stored["outer"] == "KERNEL"
    assert stored["inner"] == "OPERATOR_TUNING"
    assert stored["round_no"] == 3, "旧键值零改"
    assert stored["stop_reason"] is None
    # history：逐条按 to 侧补双键、旧键全保留
    (decide_to_profile, attr_to_ot) = stored["history"]
    assert decide_to_profile["to"] == "PROFILE"
    assert decide_to_profile["outer"] == "PRELUDE", "to 侧分解＝迁入相位的层"
    assert decide_to_profile["inner"] == "PROFILE"
    assert decide_to_profile["reason"] == "keep_continue"
    assert decide_to_profile["round_no"] == 2
    assert attr_to_ot["outer"] == "KERNEL"
    assert attr_to_ot["inner"] == "OPERATOR_TUNING"
    # 键序与写侧 to_dict 同形：phase/outer/inner 打头
    assert list(stored)[:3] == ["phase", "outer", "inner"]
    # 先备后改：备份件＝走链前原件逐字节等同
    backup = (
        tmp_path
        / "state"
        / "migration_backup"
        / "v1-phase-dual-layer"
        / "state"
        / "phase.json"
    )
    assert backup.read_bytes() == original
    # 记账：事件带补键事实（phase/outer/history 计数）——按名字选行，
    # 不绑链上第几级（v0 起走时前面还有 hotspots 一笔）
    payload = next(p for _, p in events if p["name"] == "phase-dual-layer")
    assert payload["from_version"] == 1
    assert payload["phase"] == "OPERATOR_TUNING"
    assert payload["outer"] == "KERNEL"
    assert payload["history_entries"] == 2
    assert payload["history_keyed"] == 2
    assert payload["history_unkeyed"] == 0


def test_v1_walk_is_idempotent_across_interrupted_stamps(tmp_path):
    """断点续跑安全：变换毕、戳未落的盘（戳仍 1、phase.json 已双层）重走＝
    already_dual 零动作（phase.json 字节不动、不覆盖任何在场键）、戳补到位。"""
    path = _v1_phase_file(tmp_path)
    assert migration.migrate_run_dir(tmp_path) == migration.FORMAT_VERSION
    keyed = path.read_bytes()
    # 模拟断点：戳回拨到 1（phase.json 已双层的中间态）
    _stamp(tmp_path, 1, "hotspots-shared-location")

    assert migration.migrate_run_dir(tmp_path) == migration.FORMAT_VERSION
    assert path.read_bytes() == keyed, "already_dual：已补键面零改写"
    assert migration.read_format_version(tmp_path) == migration.FORMAT_VERSION


def test_v1_walk_without_phase_json_stamps_only(tmp_path):
    """phase.json 缺席＝合法输入（首持久化前崩掉的 run）：只落戳不动件、
    备份目录不落（触碰面空转）。"""
    _stamp(tmp_path, 1, "hotspots-shared-location")
    events: list[tuple[str, dict]] = []

    assert migration.migrate_run_dir(
        tmp_path, on_event=lambda t, p: events.append((t, p))
    ) == migration.FORMAT_VERSION

    assert events[0][1]["name"] == "phase-dual-layer"
    assert events[0][1]["phase_json"] is False
    assert not (tmp_path / "state" / "migration_backup").exists()
    assert not (tmp_path / "state" / "phase.json").exists()


@pytest.mark.parametrize("raw", ["not json", "[]", '{"round_no": 3}'])
def test_v1_walk_broken_phase_json_is_loud_and_intact(tmp_path, raw):
    """失败面响亮（家法 ④ 同族）：phase.json 非法 JSON／非对象／顶层 phase
    缺席 → FormatStampError——**戳不前进**（仍 1）、**原件字节完好**（备份已
    先备后改，双保险）、修复后重走照常升版。"""
    path = tmp_path / "state" / "phase.json"
    path.parent.mkdir(parents=True)
    path.write_text(raw, encoding="utf-8")
    original = path.read_bytes()
    _stamp(tmp_path, 1, "hotspots-shared-location")

    with pytest.raises(migration.FormatStampError):
        migration.migrate_run_dir(tmp_path)
    assert migration.read_format_version(tmp_path) == 1, "戳不前进"
    assert path.read_bytes() == original, "原件完好"


def test_v1_walk_unknown_phase_is_loud(tmp_path):
    """表外相位（v1 词表冻结字面量之外）＝响亮拒绝：不猜投影（猜错方向比
    拒绝贵——顶层游标是控制面事实）。DOMAIN_HYPERPARAM 与本迁移同刀出生、
    v1 戳盘面不可能有它，表内无它＝词表代差的自证。"""
    path = _v1_phase_file(tmp_path, phase="DOMAIN_HYPERPARAM")
    original = path.read_bytes()
    _stamp(tmp_path, 1, "hotspots-shared-location")

    with pytest.raises(migration.FormatStampError):
        migration.migrate_run_dir(tmp_path)
    assert migration.read_format_version(tmp_path) == 1
    assert path.read_bytes() == original


def test_v1_walk_tolerates_unkeyable_history_entries(tmp_path):
    """存档容忍：history 条目 ``to`` 缺席或表外＝该条不注入（原件语义不动）、
    计入 ``history_unkeyed``——顶层游标才是控制面事实，历史条目是档案，
    不为单条异形熔断整个 run 的迁移。"""
    history = [
        {"from": "INIT", "to": "PREFLIGHT", "reason": "preflight_ok", "round_no": 1},
        {"from": "PREFLIGHT", "reason": "broken_entry_no_to"},  # 无 to
        {"from": "PREFLIGHT", "to": "WAT", "reason": "out_of_vocab", "round_no": 1},
    ]
    path = _v1_phase_file(tmp_path, phase="PREFLIGHT", history=history)
    events: list[tuple[str, dict]] = []

    assert migration.migrate_run_dir(
        tmp_path, on_event=lambda t, p: events.append((t, p))
    ) == migration.FORMAT_VERSION

    stored = json.loads(path.read_text(encoding="utf-8"))
    ok, no_to, out_of_vocab = stored["history"]
    assert ok["outer"] == "PRELUDE" and ok["inner"] == "PREFLIGHT"
    assert "outer" not in no_to and no_to["reason"] == "broken_entry_no_to"
    assert "outer" not in out_of_vocab and out_of_vocab["to"] == "WAT"
    payload = next(p for _, p in events if p["name"] == "phase-dual-layer")
    assert payload["history_entries"] == 3
    assert payload["history_keyed"] == 1
    assert payload["history_unkeyed"] == 2


def test_phase_migration_touches_the_phase_seat():
    """触碰面钉：phase-dual-layer 只碰 ``state/phase.json``（history 随它
    全量落盘，单触碰面即全覆盖——多一个 glob 就多一份备份面）。"""
    entry = _phase_migration()
    assert entry.name == "phase-dual-layer"
    assert entry.touches == ("state/phase.json",)


# ---------------------------------------------------- v2→3 换词（S4b-8）


def _rekey_migration() -> migration.FormatMigration:
    return next(m for m in migration.MIGRATIONS if m.version == 2)


def _v2_phase_file(tmp_path: Path, *, phase: str = "ATTRIBUTION", history=None):
    """出：v2 戳的双层 phase.json（换词迁移的输入面＝v1 迁移的产物形态：
    顶层与 history 条目均带 v1 冻结词表的双键）。"""
    if history is None:
        history = [
            {
                "from": "PROFILE",
                "to": "ATTRIBUTION",
                "to_letter": "A",
                "reason": "profile_ready",
                "round_no": 1,
                "gate_results": {},
            },
            {
                "from": "ATTRIBUTION",
                "from_letter": "A",
                "to": "OPERATOR_TUNING",
                "to_letter": "O",
                "reason": "candidate_selected",
                "round_no": 1,
                "gate_results": {},
            },
            {
                "from": "OPERATOR_TUNING",
                "to": "ATTRIBUTION",
                "to_letter": "A",
                "reason": "reject_env_or_build",
                "round_no": 1,
                "gate_results": {},
            },
        ]
    for entry in history:
        if isinstance(entry, dict) and "outer" not in entry:
            layers = migration._PHASE_LAYERS_V1.get(entry.get("to"))  # noqa: SLF001
            if layers is not None:
                entry["outer"], entry["inner"] = layers
    outer, inner = migration._PHASE_LAYERS_V1[phase]  # noqa: SLF001
    path = tmp_path / "state" / "phase.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "phase": phase,
                "outer": outer,
                "inner": inner,
                "round_no": 3,
                "entered_at": "2026-11-01T01:00:00+00:00",
                "history": history,
                "blocked_from": None,
                "blocked_reason": None,
                "blocked_detail": {},
                "stop_reason": None,
                "macro_cycle": 0,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    _stamp(tmp_path, 2, "phase-dual-layer")
    return path


def test_v2_walk_rekeys_the_phase_words(tmp_path):
    """S4b-8 主面：v2 戳的双层 phase.json 走链＝词面翻译到位——顶层座位
    ATTRIBUTION→G_PLAN（双键同步）、宏边目标按边换（PROFILE→ATTRIBUTION＝
    E′、OT→ATTRIBUTION＝F）、座位词 from 侧换名、字母简写同步、其余键值
    零改、先备后改、事件记账带换词事实。"""
    path = _v2_phase_file(tmp_path)
    original = path.read_bytes()
    events: list[tuple[str, dict]] = []

    assert migration.migrate_run_dir(
        tmp_path, on_event=lambda t, p: events.append((t, p))
    ) == migration.FORMAT_VERSION

    stored = json.loads(path.read_text(encoding="utf-8"))
    assert stored["phase"] == "G_PLAN"
    assert stored["outer"] == "KERNEL"
    assert stored["inner"] == "G_PLAN"
    assert stored["round_no"] == 3, "旧键值零改"
    assert stored["stop_reason"] is None
    entry, ot_exit, ot_reject = stored["history"]
    assert (entry["from"], entry["to"]) == ("PROFILE", "E_PRIME_REPROFILE")
    assert (entry["outer"], entry["inner"]) == (
        "KERNEL", "E_PRIME_REPROFILE",
    )
    assert entry["to_letter"] == "E′"
    assert entry["round_no"] == 1
    assert (ot_exit["from"], ot_exit["to"]) == ("G_PLAN", "OPERATOR_TUNING")
    assert ot_exit["from_letter"] == "G"
    assert (ot_exit["outer"], ot_exit["inner"]) == (
        "KERNEL", "OPERATOR_TUNING",
    )
    assert (ot_reject["from"], ot_reject["to"]) == (
        "OPERATOR_TUNING", "F_DISTILL",
    )
    assert (ot_reject["outer"], ot_reject["inner"]) == ("KERNEL", "F_DISTILL")
    assert ot_reject["to_letter"] == "F"
    # 先备后改：备份件＝走链前原件逐字节等同
    backup = (
        tmp_path
        / "state"
        / "migration_backup"
        / "v2-phase-word-rekey"
        / "state"
        / "phase.json"
    )
    assert backup.read_bytes() == original
    # 记账：事件带换词事实
    payload = next(p for _, p in events if p["name"] == "phase-word-rekey")
    assert payload["from_version"] == 2
    assert payload["to_version"] == migration.FORMAT_VERSION
    assert payload["rekeyed"] is True
    assert payload["phase"] == "G_PLAN"
    assert payload["history_rekeyed"] == 3


def test_v2_walk_is_idempotent_across_interrupted_stamps(tmp_path):
    """断点续跑安全：变换毕、戳未落的盘（戳仍 2、词面已换）重走＝零动作
    （phase.json 字节不动）、戳补到位。"""
    path = _v2_phase_file(tmp_path)
    assert migration.migrate_run_dir(tmp_path) == migration.FORMAT_VERSION
    rekeyed = path.read_bytes()
    # 模拟断点：戳回拨到 2（词面已换的中间态）
    _stamp(tmp_path, 2, "phase-dual-layer")

    assert migration.migrate_run_dir(tmp_path) == migration.FORMAT_VERSION
    assert path.read_bytes() == rekeyed, "词面已换：零改写"
    assert migration.read_format_version(tmp_path) == migration.FORMAT_VERSION


def test_v2_walk_without_old_words_writes_nothing(tmp_path):
    """当前词面的盘零动作零写——换词只认旧词在场。"""
    path = _v2_phase_file(
        tmp_path,
        phase="OPERATOR_TUNING",
        history=[
            {
                "from": "G_PLAN",
                "from_letter": "G",
                "to": "OPERATOR_TUNING",
                "to_letter": "O",
                "reason": "candidate_selected",
                "round_no": 1,
                "gate_results": {},
            }
        ],
    )
    original = path.read_bytes()
    events: list[tuple[str, dict]] = []

    assert migration.migrate_run_dir(
        tmp_path, on_event=lambda t, p: events.append((t, p))
    ) == migration.FORMAT_VERSION

    assert path.read_bytes() == original, "当前词面：一个字节不改"
    payload = next(p for _, p in events if p["name"] == "phase-word-rekey")
    assert payload["rekeyed"] is False


def test_v2_walk_without_phase_json_stamps_only(tmp_path):
    """phase.json 缺席＝合法输入（首持久化前崩掉的 run）：只落戳不动件、
    备份目录不落（触碰面空转）。"""
    _stamp(tmp_path, 2, "phase-dual-layer")
    events: list[tuple[str, dict]] = []

    assert migration.migrate_run_dir(
        tmp_path, on_event=lambda t, p: events.append((t, p))
    ) == migration.FORMAT_VERSION

    assert events[0][1]["name"] == "phase-word-rekey"
    assert events[0][1]["phase_json"] is False
    assert not (tmp_path / "state" / "migration_backup").exists()
    assert not (tmp_path / "state" / "phase.json").exists()


@pytest.mark.parametrize("raw", ["not json", "[]", '{"round_no": 3}'])
def test_v2_walk_broken_phase_json_is_loud_and_intact(tmp_path, raw):
    """失败面响亮（家法 ④ 同族）：phase.json 非法 JSON／非对象／顶层 phase
    缺席或表外 → FormatStampError——**戳不前进**（仍 2）、**原件字节完好**。"""
    path = tmp_path / "state" / "phase.json"
    path.parent.mkdir(parents=True)
    path.write_text(raw, encoding="utf-8")
    original = path.read_bytes()
    _stamp(tmp_path, 2, "phase-dual-layer")

    with pytest.raises(migration.FormatStampError):
        migration.migrate_run_dir(tmp_path)
    assert migration.read_format_version(tmp_path) == 2, "戳不前进"
    assert path.read_bytes() == original, "原件完好"


def test_rekey_migration_touches_the_phase_seat():
    """触碰面钉：phase-word-rekey 只碰 ``state/phase.json``（换词随 history
    全量落盘，单触碰面即全覆盖）。"""
    entry = _rekey_migration()
    assert entry.name == "phase-word-rekey"
    assert entry.touches == ("state/phase.json",)


def test_frozen_v1_layers_keep_historical_mapping():
    """旧盘迁移按冻结词表执行，不依赖当前已删的相位和迁移边。"""
    v1 = migration._PHASE_LAYERS_V1  # noqa: SLF001
    rekey = migration._REKEY_WORD  # noqa: SLF001
    assert v1["OPERATOR_TUNING"] == ("KERNEL", "OPERATOR_TUNING")
    assert rekey["ATTRIBUTION"] == "G_PLAN"
    assert set(rekey) <= set(v1)
    assert set(migration._REKEY_EDGE).issubset(  # noqa: SLF001
        {(source, target) for source in v1 for target in v1}
    )
    assert all(
        target in migration._REKEY_LAYERS  # noqa: SLF001
        for target in migration._REKEY_EDGE.values()  # noqa: SLF001
    )


# ------------------------------------------------- store 挂载面（S3f 装载点）


def test_store_open_walks_the_chain_and_accounts(tmp_path):
    """装载点（S0 注记的升级位）：开库即走链——无戳存量盘升到当前版（逐级
    各一笔），迁移事件落进本 run 事件流（from/to/明细）；再开零动作（已到
    位盘不重复记账——事件数稳定为链长）。"""
    run_dir = tmp_path / "run"
    _legacy_neutral(run_dir, 1, "LegacyOp")
    store = StateStore(run_dir, "walk-mount")
    try:
        assert store.format_version == migration.FORMAT_VERSION
        assert (run_dir / "hotspots_neutral.json").is_file(), "装载即迁移：共享位就绪"
        records = store.events(event_type=migration.MIGRATION_EVENT)
        assert len(records) == len(migration.MIGRATIONS)
        first, second, third = (record["payload"] for record in records)
        assert first["from_version"] == 0
        assert first["to_version"] == 1
        assert first["name"] == "hotspots-shared-location"
        assert first["moved"]["from"] == "round-1/hotspots_neutral.json"
        assert second["from_version"] == 1
        assert second["to_version"] == 2
        assert second["name"] == "phase-dual-layer"
        assert second["phase_json"] is False, "本 run 无 phase.json＝只落戳"
        assert third["from_version"] == 2
        assert third["to_version"] == migration.FORMAT_VERSION
        assert third["name"] == "phase-word-rekey"
        assert third["phase_json"] is False, "本 run 无 phase.json＝只落戳"
    finally:
        store.close()
    store = StateStore(run_dir, "walk-mount")
    try:
        assert store.format_version == migration.FORMAT_VERSION
        assert len(store.events(event_type=migration.MIGRATION_EVENT)) == len(
            migration.MIGRATIONS
        )
    finally:
        store.close()


def test_store_open_refuses_newer_format_loudly(tmp_path):
    """家法 ④ 装载面：开库＝全装载面（coordinator/CLI/MCP）的 chokepoint，
    更新盘在此熔断——NewerFormatError 向上传播（本构建拒解读，无静默降级）。"""
    run_dir = tmp_path / "run"
    store = StateStore(run_dir, "first-open")
    store.close()
    _stamp(run_dir, migration.FORMAT_VERSION + 1, "from-the-future")
    with pytest.raises(migration.NewerFormatError):
        StateStore(run_dir, "refuse-newer")


# ---------------------------------------------------------------- 语料面


def test_corpus_registry_consistent():
    """登记面↔盘面对账：active 必在盘、盘上必登记（空跑不绿跑的门禁）。"""
    assert_registry_consistent()


@pytest.mark.parametrize(
    "fixture_dir", active_fixtures(), ids=[p.name for p in active_fixtures()]
)
def test_real_chain_walks_the_corpus_evidence_intact(
    tmp_path, fixture_dir
):
    """家法 ③（S3f 起钉真实链）：每个语料走 v0→当前版——**证据面逐字节
    不变**，唯一合法新面＝版本戳＋v0 搬移面（旧位有轮私有中性件才有：最高
    轮搬 run 级共享位＋先备后改）＋v1 双层补键面（有 phase.json 就有：改写
    件＋备份对照物）＋v2 换词面（有 phase.json 就有：改写件＋备份对照物）。
    形态只认盘面事实推导，不做 fixture 名字特判——名字约定
    属登记面，不进契约面：

    * **空转形**（全保真档均系迁移纪元前的 v0 盘、旧位无中性件）：搬移
      面空转＝S3f 迁移的设计常量，delta 只有版本戳＋phase.json 两级迁移面；
      游标/轮次/history/产物面全在快照里照读（on_event 不传＝事件流零触
      碰，迁移不洗账）。
    * **搬移形**（orch-smoke 蒸馏件的 round-6 合成中性件）：delta 封闭
      集合＝版本戳＋旧位删件＋备份对照物＋共享位新件＋phase.json 两级
      迁移面；事件流/state/⑥e 轮 tuning_result 等其余证据面一个字节不改。
    * **v1 补键不变式**（S4a-5 逐件登记）：phase.json 旧键值零改（顶层
      逐键对账、history 逐条对账）、``outer``/``inner`` 按冻结词表落（to
      侧分解）、备份件与走链前原件 sha256 逐字节等同——断言面＝换词迁移
      的备份件（先备后改链条的中间态）。
    * **v2 换词不变式**（S4b-8 逐件登记）：词面按换词/换边表翻译、字母
      简写与双键同步、其余键值零改、非换词条目逐字节原样。

    在**拷贝**上跑（语料库只读纪律——写面只许发生在拷贝上）。后续迁移
    落位时，各自的「改造什么/保什么」不变式在此逐件登记。

    真语料级适配（S0-1 入库后）：copytree 走 :func:`_lp` 长路径前缀（语料
    深树成员名到 232 字符、超 MAX_PATH 处裸 copytree 当场 WinError 206）；
    拷贝树测试自清（finally、ignore_errors——MAX_PATH 外 pytest 自身删不动
    语料级拷贝，不自清 tmp 垃圾按会话累积；失败态由语料的确定性重跑复现，
    不靠残树取证）。快照的哈希/长路径面见 :func:`_snapshot`。
    """
    work = tmp_path / fixture_dir.name
    try:
        shutil.copytree(_lp(fixture_dir), _lp(work))
        before = _snapshot(work)
        result = migration.migrate_run_dir(work)
        after = _snapshot(work)
        assert result == migration.FORMAT_VERSION, "语料＝v0 存量盘，走链升到当前版"
        delta = {
            key
            for key in set(before) | set(after)
            if before.get(key) != after.get(key)
        }
        shared_rel = "hotspots_neutral.json"
        assert shared_rel not in before, (
            "语料预设：run 级共享位无件（在场守卫形态另由单测钉，语料面"
            "只验无冲突形态）"
        )
        # 空转形/搬移形共用的盘面事实：旧位轮私有中性件（迁移纪元前的
        # 真机档没有；蒸馏件带合成靶件）
        legacy_rels = sorted(
            rel
            for rel in before
            if rel.startswith("round-")
            and rel.endswith("/hotspots_neutral.json")
        )
        move = next(m for m in migration.MIGRATIONS if m.version == 0)
        phase_move = next(m for m in migration.MIGRATIONS if m.version == 1)
        rekey_move = next(m for m in migration.MIGRATIONS if m.version == 2)
        stamp_key = str(STAMP).replace("\\", "/")
        expected = {stamp_key}
        for rel in legacy_rels:
            expected |= {
                rel,
                shared_rel,
                f"{migration.backup_rel_dir(move).as_posix()}/{rel}",
            }
        # v1 补键面＋v2 换词面（语料档均带单层 phase.json；无件的形态由
        # 单测钉）——两级各改写一次、各留一份备份对照物
        phase_rel = "state/phase.json"
        if phase_rel in before:
            expected |= {
                phase_rel,
                f"{migration.backup_rel_dir(phase_move).as_posix()}/{phase_rel}",
                f"{migration.backup_rel_dir(rekey_move).as_posix()}/{phase_rel}",
            }
        assert delta == expected, (
            "新面封闭集合：版本戳＋（旧位有中性件时）搬移三面＋（有 "
            "phase.json 时）补键两面＋换词两面；其余证据面一个字节不改"
        )
        backup_root = work / "state" / "migration_backup"
        if not legacy_rels:
            assert not (
                work / shared_rel
            ).exists(), "空转形成立（语料旧位无中性件）且走链未搬任何件"
            if phase_rel in before:
                # v1 备份面在场（hotspots 空转不等于全链空转）
                assert (
                    backup_root / "v1-phase-dual-layer" / "state" / "phase.json"
                ).is_file()
            else:
                assert not backup_root.exists(), "触碰面空转：备份目录不落"
        else:
            highest = max(
                legacy_rels,
                key=lambda rel: int(rel.split("/", 1)[0].removeprefix("round-")),
            )
            assert after[shared_rel] == before[highest], (
                "最高轮件＝现行先验（move 语义：共享位与原件逐字节等同）"
            )
            backup_dir = work / migration.backup_rel_dir(move)
            for rel in legacy_rels:
                backup_file = backup_dir / rel
                assert backup_file.is_file(), f"先备后改：{rel}"
                backup_key = (
                    str(backup_file.relative_to(work)).replace("\\", "/")
                )
                assert after[backup_key] == before[rel], (
                    f"备份对照物 sha256 逐字节等同走链前原件：{rel}"
                )
                if rel == highest:
                    assert rel not in after, "最高轮搬走＝move 不留副本"
                else:
                    assert after[rel] == before[rel], "非最高轮旧位件原样留档"
        # v1 补键不变式（S4a-5 逐件登记）：旧键值零改、双键按冻结词表落
        # （to 侧分解）、备份件与走链前原件 sha256 逐字节等同——断言面＝
        # 换词迁移的备份件（先备后改链条的中间态＝v1 的产物）
        if phase_rel in before:
            backup_phase = (
                work / migration.backup_rel_dir(phase_move) / "state" / "phase.json"
            )
            backup_key = str(backup_phase.relative_to(work)).replace("\\", "/")
            assert after[backup_key] == before[phase_rel], (
                "备份对照物 sha256 逐字节等同走链前原件"
            )
            original = json.loads(backup_phase.read_text(encoding="utf-8"))
            keyed = json.loads(
                (
                    work / migration.backup_rel_dir(rekey_move) / "state" / "phase.json"
                ).read_text(encoding="utf-8")
            )
            assert set(keyed) == set(original) | {"outer", "inner"}
            for key, value in original.items():
                if key == "history":
                    continue
                assert keyed[key] == value, f"旧键值零改：{key}"
            layers = migration._PHASE_LAYERS_V1[keyed["phase"]]  # noqa: SLF001
            assert keyed["outer"] == layers[0]
            assert keyed["inner"] == layers[1]
            old_history = original.get("history")
            if isinstance(old_history, list):
                new_history = keyed["history"]
                assert len(new_history) == len(old_history)
                for old_entry, new_entry in zip(old_history, new_history):
                    if not isinstance(old_entry, dict) or "outer" in old_entry:
                        assert new_entry == old_entry, "异形/已键条目原样"
                        continue
                    entry_layers = migration._PHASE_LAYERS_V1.get(  # noqa: SLF001
                        old_entry.get("to")
                    )
                    if entry_layers is None:
                        assert new_entry == old_entry, "表外 to 存档容忍：原样"
                        continue
                    assert set(new_entry) == set(old_entry) | {"outer", "inner"}
                    for key, value in old_entry.items():
                        assert new_entry[key] == value
                    assert new_entry["outer"] == entry_layers[0]
                    assert new_entry["inner"] == entry_layers[1]
            # v2 换词不变式（S4b-8 逐件登记）：词面按换词/换边表翻译、
            # 字母简写与双键同步、其余键值零改、非换词条目逐字节原样
            final = json.loads(
                (work / "state" / "phase.json").read_text(encoding="utf-8")
            )
            assert set(final) == set(keyed)
            for key, value in keyed.items():
                if key in ("phase", "outer", "inner", "history"):
                    continue
                assert final[key] == value, f"换词不碰旧键值：{key}"
            if keyed["phase"] in migration._REKEY_WORD:  # noqa: SLF001
                new_word = migration._REKEY_WORD[keyed["phase"]]  # noqa: SLF001
                outer, inner = migration._REKEY_LAYERS[new_word]  # noqa: SLF001
                assert final["phase"] == new_word
                assert (final["outer"], final["inner"]) == (outer, inner)
            else:
                assert final["phase"] == keyed["phase"]
                assert final["outer"] == keyed["outer"]
                assert final["inner"] == keyed["inner"]
            keyed_history = keyed.get("history")
            if isinstance(keyed_history, list):
                final_history = final["history"]
                assert len(final_history) == len(keyed_history)
                for keyed_entry, final_entry in zip(keyed_history, final_history):
                    old_frm, old_to = keyed_entry.get("from"), keyed_entry.get("to")
                    new_frm, new_to = migration._rekey_edge(old_frm, old_to)  # noqa: SLF001
                    if (new_frm, new_to) == (old_frm, old_to):
                        assert final_entry == keyed_entry, "非换词条目原样"
                        continue
                    assert final_entry.get("from") == new_frm
                    assert final_entry.get("to") == new_to
                    for key, value in keyed_entry.items():
                        if key in (
                            "from",
                            "to",
                            "from_letter",
                            "to_letter",
                            "outer",
                            "inner",
                        ):
                            continue
                        assert final_entry[key] == value
                    if "from_letter" in keyed_entry:
                        assert final_entry["from_letter"] == (
                            migration._REKEY_LETTER[new_frm]  # noqa: SLF001
                            if new_frm in migration._REKEY_LETTER  # noqa: SLF001
                            else keyed_entry["from_letter"]
                        )
                    if "to_letter" in keyed_entry:
                        assert final_entry["to_letter"] == (
                            migration._REKEY_LETTER[new_to]  # noqa: SLF001
                            if new_to in migration._REKEY_LETTER  # noqa: SLF001
                            else keyed_entry["to_letter"]
                        )
                    if "outer" in keyed_entry:
                        entry_layers = migration._REKEY_LAYERS.get(new_to)  # noqa: SLF001
                        if entry_layers is None:
                            assert (
                                final_entry["outer"],
                                final_entry["inner"],
                            ) == (keyed_entry["outer"], keyed_entry["inner"])
                        else:
                            assert (
                                final_entry["outer"],
                                final_entry["inner"],
                            ) == entry_layers
        assert migration.read_format_version(work) == migration.FORMAT_VERSION
    finally:
        shutil.rmtree(_lp(work), ignore_errors=True)
