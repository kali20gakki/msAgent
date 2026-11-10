"""读时迁移链基架的自身测试（v7 S0-4，开发计划 §4.2 家法逐条）。

分层：

- **probe 面**（``read_format_version``）：无戳＝0 / 有戳读数 / 坏戳响亮 /
  布尔版本溜不进整数检查；
- **走链面**（``migrate_run_dir``）：家法 ② 记账三件套（备份/新戳/事件）；
  家法 ④ 拒新读先判后走（一次都不动）；幂等（先备后改 + transform 幂等约束
  的断点续跑语义）；链缺口拒绝；**v0 存量盘零写副作用**（走链前后盘面逐
  字节不变——「每阶段不影响生产」的机器面承诺）；
- **store 挂载面**：``StateStore.format_version`` 属性落位（probe-only，
  S0 唯一生产触碰）；
- **语料面**（家法 ③ 的 S0 现状＝恒等链）：每个 active 语料走链＝零改动。
  真实迁移落位后，这里长出「迁移 → 断言游标/轮次/history/产物指针不变式」
  的逐迁移用例（v1 双层 phase.json、v2 op_state 词表……届时逐件登记）。

走链用例用假链（monkeypatch ``MIGRATIONS`` / ``FORMAT_VERSION``）：真实
迁移一个还没有，但走链骨架的记账纪律必须现在就钉死——首个迁移落位时它
不再改骨架、只登记新行。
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


def test_identity_chain_writes_nothing(tmp_path):
    """v0 盘 × 空链＝零写副作用（宪法 #6「不影响生产」的机器面）。"""
    _stamp(tmp_path, 0, "pre-epoch")
    (tmp_path / "round-1").mkdir()
    (tmp_path / "round-1" / "hotspots.json").write_text("{}", encoding="utf-8")
    before = _snapshot(tmp_path)
    assert migration.migrate_run_dir(tmp_path) == 0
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


# ------------------------------------------------------- store 挂载面（probe）


def test_store_mounts_probe_attribute(tmp_path):
    """S0 唯一生产触碰：开库后挂 ``format_version``（无戳存量 run＝0）。
    既有 store 行为零改——其余全部面由全量回归的 3245 用例守着。"""
    store = StateStore(tmp_path / "run", "probe-mount")
    try:
        assert store.format_version == 0
    finally:
        store.close()


def test_store_probe_reads_stamped_run(tmp_path):
    """有戳的盘开库读到戳版本（为 S3+ 走链入口预留的事实面）。"""
    run_dir = tmp_path / "run"
    store = StateStore(run_dir, "probe-stamped")
    store.close()
    _stamp(run_dir, 7, "future-shape")
    store = StateStore(run_dir, "probe-stamped")
    try:
        assert store.format_version == 7
    finally:
        store.close()


# ---------------------------------------------------------------- 语料面


def test_corpus_registry_consistent():
    """登记面↔盘面对账：active 必在盘、盘上必登记（空跑不绿跑的门禁）。"""
    assert_registry_consistent()


@pytest.mark.parametrize(
    "fixture_dir", active_fixtures(), ids=[p.name for p in active_fixtures()]
)
def test_identity_migration_leaves_corpus_untouched(
    tmp_path, fixture_dir
):
    """家法 ③ S0 面：每个语料走恒等链＝**零改动**。

    在**拷贝**上跑（语料库只读纪律——未来迁移落位后本用例长成「迁移→断言
    游标/轮次/history/产物指针不变式」，写面只许发生在拷贝上）。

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
        assert result == 0, "S0 恒等链：语料应为 v0 盘"
        assert after == before, "恒等链不得改写语料盘面一个字节"
        assert migration.read_format_version(work) == 0
    finally:
        shutil.rmtree(_lp(work), ignore_errors=True)
