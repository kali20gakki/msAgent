"""全保真语料 → 蒸馏薄切面构建器（测试用例方案 v2，2026-11-11）。

背景（事故叙事）：S0 期把真机 run 档全保真快照（GB 级）原样入仓，S3 胖件
commit 2a3936a0 压断 origin 拉码——2026-11-11 用户直令「不允许推 GB 级测试
用例文件」。本构建器把全保真档**蒸馏**成随仓分发的 KB～MB 级薄件（登记表
``status: active`` 的入仓常驻层）；全保真原件留 local-only 层（``local``，
不随仓走、缺席软跳）。方案全文见 workspace 设计档
``docs/方案设计/测试用例方案-语料分层与守卫-1111.md``。

蒸馏面与消费面**逐面对账**（回放/走链读什么，蒸馏就保什么、其余剔除）：

- ``events/events.jsonl``：只保留回放消费三类型（``phase_decision`` /
  ``op_decision`` / ``code_change``——复算行与漂移归因锚的来源，见
  ``replay_harness.py``）的行，**逐字节原样**（复算保真零损失）；其余事件
  类型（task/intent/service 流水）对账零消费、剔除。
- ``state/`` 薄件逐名拷贝（``phase.json`` 终态事实、``op-r*.json``、
  ``verdict-*``/``rollback-*`` 等小 JSON）；**``coordinator.db`` 剔除**——
  SQLite 是取证真源不是移交档案面（replay 只认 jsonl），且过尺寸帽。
- ``final_report.md`` 照抄（终态事实的在场性）。
- ``round-*/tuning/**/tuning_result.json`` 照抄（⑥e 申报一致性不变式的
  盘面证据）。
- **合成件**：最高轮落一个 v0 形 ``hotspots_neutral.json``（迁移链
  v0→v1 搬移面的语料级靶件——全保真档均系迁移纪元前的盘、无此件，合成件
  按 distill 词表门 schema 落、经真校验器自证后写入），provenance 披露。

用法（持档机器上跑一次，产物 commit）::

    .venv/Scripts/python.exe tests/characterization/distill_corpus.py \
        --source tests/characterization/fixtures/<全保真档> \
        --out tests/characterization/fixtures/<名>-distilled-<冻结日期>

构建期自背书：尺寸超帽当场拒（帽与 ``test_repo_hygiene.py`` 同数同源）；
产物 provenance（``_provenance/distill.json``）记全量剔除/保留/合成清单。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

#: 回放消费三类型（replay_harness 的复算行与漂移锚——加类型＝两边同改）
KEEP_EVENT_TYPES = ("phase_decision", "op_decision", "code_change")

#: state 薄件拷贝名单（glob 相对 state/）——终端态/轮状态小件，全保真档里
#: 逐件都在、蒸馏逐件对账；不在的照实缺席（缺席保护在消费方）
_THIN_STATE_GLOBS = (
    "phase.json",
    "code_id.json",
    "health.json",
    "intent.json",
    "op-r*.json",
    "rejected_ops.json",
    "effective_state.json",
    "effective_reconcile.json",
    "verdict-*.json",
    "rollback-*.json",
)

#: 尺寸帽（字节）＝ tests/ 单件帽（test_repo_hygiene.py 同数同源）；超帽
#: 构建器自拒——帽若调整，两处同改
SIZE_CAP_BYTES = 5 * 1024 * 1024

#: 合成中性件的 notes 披露（「共享证据」面不得混进无来历内容）
_SYNTH_NOTE = (
    "蒸馏件合成先验：迁移链 v0→v1 搬移面的语料级靶件（源档年代早于 S3f、"
    "无真实中性件）；非真实归因产出，不得当证据引用。构建面见 "
    "_provenance/distill.json"
)


def _fail(message: str) -> None:
    print(f"distill_corpus: {message}", file=sys.stderr)
    raise SystemExit(1)


def _distill_events(source: Path, out: Path) -> dict[str, int]:
    """事件流蒸馏：三类型行逐字节保留、其余剔除。出：各类型保留行数。"""
    src = source / "events" / "events.jsonl"
    if not src.is_file():
        _fail(f"源档缺事件流：{src}")
    counts: dict[str, int] = {name: 0 for name in KEEP_EVENT_TYPES}
    dropped = 0
    dst = out / "events" / "events.jsonl"
    dst.parent.mkdir(parents=True, exist_ok=True)
    with src.open("rb") as handle, dst.open("wb") as sink:
        for raw in handle:
            line = raw.rstrip(b"\r\n")
            if not line:
                continue  # 空行不保留（jsonl 语义面没有它的席位）
            try:
                kind = json.loads(line).get("type")
            except json.JSONDecodeError:
                _fail("源档事件流含撕裂尾行——全保真档先修残件再蒸馏")
            if kind in counts:
                counts[kind] += 1
                sink.write(line + b"\n")
            else:
                dropped += 1
    if counts["phase_decision"] == 0:
        _fail("蒸馏后零 phase_decision——回放面对账不到任何判定，源档不对")
    print(f"  events: 保留 {sum(counts.values())} 行 {counts}，剔除 {dropped} 行")
    return counts


def _copy_if_small(
    src: Path, rel: str, out: Path, written: list[dict[str, int]]
) -> None:
    """逐字节拷贝单件到 ``out/rel`` 并记账（超帽单件自拒——薄件层没有它的席位）。"""
    size = src.stat().st_size
    if size > SIZE_CAP_BYTES:
        _fail(f"薄件 {rel} 单件 {size} 过尺寸帽 {SIZE_CAP_BYTES}——不建蒸馏件")
    dst = out / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    written.append({"rel": rel, "bytes": size})


def _synthesize_neutral(out: Path, round_no: int) -> str:
    """最高轮落 v0 形中性件（合成靶件）：schema 经真校验器自证后写入。"""
    doc = {
        "stack_fingerprint": {
            "code_id": "distilled-fixture-synthetic-prior",
            "round_no": round_no,
            "bases": {},
        },
        "mode": "lightweight",
        "top_n": [],
        "notes": [_SYNTH_NOTE],
    }
    from msagent.tuner_orchestrator.state.schema import validate_hotspots_neutral

    errors = validate_hotspots_neutral(
        doc, path=f"round-{round_no}/hotspots_neutral.json"
    )
    if errors:
        _fail("合成中性件过不了词表门（构建器面 bug，不是语料问题）：" + str(errors))
    rel = f"round-{round_no}/hotspots_neutral.json"
    path = out / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"  synthesized: {rel}")
    return rel


def distill(source: Path, out: Path) -> dict[str, int]:
    """蒸馏主流程。出：件数统计（provenance 记账用）。"""
    if out.exists():
        _fail(f"目标档已在盘：{out}——蒸馏件冻结纪律，重蒸须先显式删（--force 不设）")
    out.mkdir(parents=True)
    written: list[dict[str, int]] = []

    counts = _distill_events(source, out)

    state_dir = source / "state"
    if state_dir.is_dir():
        for pattern in _THIN_STATE_GLOBS:
            for src in sorted(state_dir.glob(pattern)):
                if src.is_file():
                    _copy_if_small(
                        src, f"state/{src.name}", out, written
                    )

    report = source / "final_report.md"
    if report.is_file():
        _copy_if_small(report, "final_report.md", out, written)

    for src in sorted(source.glob("round-*/tuning/tuning_result.json")) + sorted(
        source.glob("round-*/tuning/*/tuning_result.json")
    ):
        _copy_if_small(
            src, src.relative_to(source).as_posix(), out, written
        )

    rounds = {
        int(path.name.removeprefix("round-"))
        for path in out.glob("round-*")
        if path.is_dir()
    }
    synth_rel = None
    if rounds:
        synth_rel = _synthesize_neutral(out, max(rounds))

    total = sum(item["bytes"] for item in written)
    out_events = (out / "events" / "events.jsonl").stat().st_size
    total += out_events
    if synth_rel:  # 合成件也是产物账的一部分（provenance 自件不计＝自指豁免）
        total += (out / synth_rel).stat().st_size
    if total > SIZE_CAP_BYTES:
        shutil.rmtree(out)
        _fail(f"蒸馏件总量 {total} 超尺寸帽 {SIZE_CAP_BYTES}——已回滚，先缩蒸馏面")

    provenance = {
        "schema": 1,
        "source": source.name,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "keep_event_types": list(KEEP_EVENT_TYPES),
        "kept_event_counts": counts,
        "excluded": {
            "state/coordinator.db": "SQLite 取证真源非移交档案面（replay 只认 jsonl）＋过尺寸帽",
            "events 其余类型": "回放/走链零消费",
            "round 工作区大件（msopprof/编译产物/服务日志）": "回放/走链零消费",
        },
        "synthesized": [synth_rel] if synth_rel else [],
        "files": written,
        "total_bytes": total,
    }
    prov_path = out / "_provenance" / "distill.json"
    prov_path.parent.mkdir(parents=True, exist_ok=True)
    prov_path.write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"  provenance: {prov_path.relative_to(out)}")
    print(f"蒸馏毕：{out.name} 共 {total} 字节（帽 {SIZE_CAP_BYTES}）")
    return counts


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--source",
        required=True,
        type=Path,
        help="全保真语料档（local-only 层，含完整 events/events.jsonl）",
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="蒸馏件目标目录（命名约定 <源档名>-distilled-<冻结日期>）",
    )
    args = parser.parse_args(argv)
    if not args.source.is_dir():
        _fail(f"源档不在盘：{args.source}")
    distill(args.source.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
