"""E′ 两档用例（S3a 轻量档 distill_light / S3d 全量档 distill_full）。

开发计划 §S3：ATTRIBUTION 相内两步化的 E′ 步。轻量档（S3a）＝纯程序档，
读 profile 原料（op_shape_topn.csv 预聚合摘要＋kernel_details.csv 通信行）
产域中立 Top-N；全量档（S3d）＝analyst 咨询档，同一 schema 经
``attribution.distill`` 提案落盘。
契约面：多源排行（算子面＋通信面同池）、截断 rank 摘出（判据单源在
manifest）、hcom 行路由通信面不双记、判断权留 G（不赋 dsl）、在场与可读
两事实分家（材料不可解析仍返回载荷、缺失面进 notes）；全量档另加＝档别
与栈指纹由控制面组（提案方自报不采信）、失败整提案拒收不落盘。
"""

import csv
import json
from pathlib import Path

import pytest

from msagent.tuner_orchestrator.executors import distill
from msagent.tuner_orchestrator.executors.base import ERROR_CONTRACT, ExecutorDeps
from msagent.tuner_orchestrator.executors.distill import distill_full, distill_light
from msagent.tuner_orchestrator.state import codeid, schema
from msagent.tuner_orchestrator.tasks.dispatcher import ExecutorRegistry
from msagent.tuner_orchestrator.tasks.model import RunnerContext, Task

_SUMMARY_HEADER = [
    "Name",
    "Input Shapes",
    "Count",
    "Device Total Duration(us)",
    "Share(%)",
    "Avg Duration(us)",
]
_KERNEL_HEADER = [
    "Name",
    "Duration(us)",
    "Type",
    "Input Shapes",
    "Accelerator Core",
]


def _write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def _seed_rank(
    run_dir: Path,
    load: str,
    rank: str,
    *,
    summary_rows: list[list[object]] | None = None,
    kernel_rows: list[list[object]] | None = None,
    scope: str = "attribution",
) -> Path:
    """出：该 rank 的 ASCEND_PROFILER_OUTPUT 路径。rank 目录名带 _ascend_pt
    尾缀（真机形态 ``rank{N}_{pid}_{ts}_ascend_pt`` 的最简合成）。``scope``
    选采集位置（S3e 钉位 ①(c) 多源）：``attribution``＝G 侧
    ``round-1/profiling/``、``e2e``＝Q 轮复采 ``round-1/e2e/profiling/``。"""
    rel = "profiling" if scope == "attribution" else "e2e/profiling"
    output = (
        run_dir / "round-1" / rel / load / "raw" / rank
        / "ASCEND_PROFILER_OUTPUT"
    )
    output.mkdir(parents=True)
    if summary_rows is not None:
        _write_csv(output / "op_shape_topn.csv", _SUMMARY_HEADER, summary_rows)
    if kernel_rows is not None:
        _write_csv(output / "kernel_details.csv", _KERNEL_HEADER, kernel_rows)
    return output


def _seed_manifest(run_dir: Path, truncated_by_load: dict[str, list[str]]) -> None:
    """真机 manifest 面的最简合成：loads.{load}.rank_completeness.truncated。"""
    loads = {
        load: {"ok": True, "rank_completeness": {"truncated": names}}
        for load, names in truncated_by_load.items()
    }
    path = run_dir / "round-1" / "profile_manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"round_no": 1, "loads": loads}, ensure_ascii=False),
        encoding="utf-8",
    )


def _summary_row(name: str, share: float, duration: float, calls: int = 10) -> list[object]:
    return [name, "2x4096", calls, duration, f"{share:.3f}", duration / calls]


def _kernel_row(
    name: str, duration: float, row_type: str = "AI Core", core: str = "AI Core"
) -> list[object]:
    return [name, duration, row_type, "2x4096", core]


def test_ai_core_shares_aggregate_across_shapes(tmp_path):
    """算子面按 Name 跨 shape 聚合：Share(%) 列直取（分母＝operator_details
    全表），payload 为中性核心三键、条目不带 dsl（判断权留 G）。"""
    _seed_rank(
        tmp_path,
        "decode_128",
        "rank0_1_ascend_pt",
        summary_rows=[
            _summary_row("GroupedMatmul", 40.0, 400_000.0, calls=1000),
            _summary_row("GroupedMatmul", 10.0, 100_000.0, calls=500),
            _summary_row("MatMulV2", 3.0, 30_000.0),
        ],
    )
    payload = distill_light(tmp_path, 1)
    assert payload is not None
    assert set(payload) == {"mode", "top_n", "notes"}
    assert payload["mode"] == "lightweight"
    scores = {entry["name"]: entry["score_pct"] for entry in payload["top_n"]}
    assert scores["GroupedMatmul"] == 50.0, "跨 shape 分享相加＝该算子总占比"
    assert scores["MatMulV2"] == 3.0
    top = payload["top_n"][0]
    assert top["name"] == "GroupedMatmul"
    assert top["evidence"] and all(
        isinstance(line, str) and line.strip() for line in top["evidence"]
    )
    assert "op_shape_topn.csv" in top["evidence"][0]
    assert "decode_128·rank0_1_ascend_pt" in top["evidence"][0]
    assert all("dsl" not in entry for entry in payload["top_n"]), "共享先验不赋 dsl"
    assert payload["notes"] and all(
        isinstance(line, str) and line.strip() for line in payload["notes"]
    )


def test_communication_face_ranks_by_busy_share(tmp_path):
    """通信面从 kernel_details 起账：分母＝同文件 busy；非通信 kernel 行只入
    分母不入池（不与算子面重复记账）。"""
    _seed_rank(
        tmp_path,
        "decode_128",
        "rank0_1_ascend_pt",
        summary_rows=[_summary_row("GroupedMatmul", 40.0, 400_000.0)],
        kernel_rows=[
            _kernel_row("GroupedMatmul", 400_000.0),
            _kernel_row("MatMulV2", 400_000.0),
            _kernel_row("hcom_all_reduce_and_all_gather", 200_000.0, row_type="COMMUNICATION"),
        ],
    )
    payload = distill_light(tmp_path, 1)
    assert payload is not None
    by_name = {entry["name"]: entry for entry in payload["top_n"]}
    comm = by_name["hcom_all_reduce_and_all_gather"]
    assert comm["score_pct"] == 20.0, "通信占比＝200000us / busy 1000000us"
    assert any("kernel_details.csv" in line for line in comm["evidence"])
    assert any("busy" in line for line in comm["evidence"])
    grouped = by_name["GroupedMatmul"]
    assert len(grouped["evidence"]) == 1, "kernel 侧非通信行不重复入池"
    assert "AI_Core" in grouped["evidence"][0]


def test_hcom_rows_in_summary_route_to_the_comm_pool(tmp_path):
    """摘要表里 hcom 名的行不进算子面、以通信面记账——同一算子不得双面重复
    计入两池。"""
    _seed_rank(
        tmp_path,
        "decode_128",
        "rank0_1_ascend_pt",
        summary_rows=[
            _summary_row("GroupedMatmul", 40.0, 400_000.0),
            _summary_row("hcom_all_reduce", 5.0, 50_000.0),
        ],
        kernel_rows=[
            _kernel_row("GroupedMatmul", 400_000.0),
            _kernel_row("hcom_all_reduce", 50_000.0, row_type="COMMUNICATION"),
        ],
    )
    payload = distill_light(tmp_path, 1)
    assert payload is not None
    comm = {entry["name"]: entry for entry in payload["top_n"]}["hcom_all_reduce"]
    # evidence 带 scope 前缀（``scope:负载·rank``，S3e 钉位 ①(c) 溯源面）——label
    # 内无「冒号＋空格」，按首个 ``": "`` 分段即得记账类型
    kinds = [line.split(": ", 1)[1].strip() for line in comm["evidence"]]
    assert all(line.startswith("通信") for line in kinds), "两源都按通信面记账"


def test_truncated_ranks_are_excluded(tmp_path):
    """manifest 判截断的 rank 不得作为排行依据（刀③ 刀D 口径，判据单源在
    manifest）；截断处置进 notes。"""
    _seed_rank(
        tmp_path,
        "decode_128",
        "rank0_1_ascend_pt",
        summary_rows=[_summary_row("SmallOp", 30.0, 300_000.0)],
    )
    _seed_rank(
        tmp_path,
        "decode_128",
        "rank1_2_ascend_pt",
        summary_rows=[_summary_row("HugeTruncatedOp", 80.0, 800_000.0)],
    )
    _seed_manifest(tmp_path, {"decode_128": ["rank1_2_ascend_pt"]})
    payload = distill_light(tmp_path, 1)
    assert payload is not None
    names = [entry["name"] for entry in payload["top_n"]]
    assert "HugeTruncatedOp" not in names
    assert "SmallOp" in names
    assert any("截断" in line and "rank1_2_ascend_pt" in line for line in payload["notes"])


def test_first_non_truncated_rank_is_primary(tmp_path):
    """首位 rank 被判截断时顺延到下一非截断 rank。"""
    _seed_rank(
        tmp_path,
        "decode_128",
        "rank0_1_ascend_pt",
        summary_rows=[_summary_row("TruncatedOp", 90.0, 900_000.0)],
    )
    _seed_rank(
        tmp_path,
        "decode_128",
        "rank1_2_ascend_pt",
        summary_rows=[_summary_row("RealOp", 25.0, 250_000.0)],
    )
    _seed_manifest(tmp_path, {"decode_128": ["rank0_1_ascend_pt"]})
    payload = distill_light(tmp_path, 1)
    assert payload is not None
    by_name = {entry["name"]: entry for entry in payload["top_n"]}
    assert "RealOp" in by_name
    assert "TruncatedOp" not in by_name
    assert "rank1_2_ascend_pt" in by_name["RealOp"]["evidence"][0]


def test_all_truncated_load_is_skipped(tmp_path):
    """全部 rank 被判截断的负载整体摘出、留披露；不产半截排行。"""
    _seed_rank(
        tmp_path,
        "decode_128",
        "rank0_1_ascend_pt",
        summary_rows=[_summary_row("Op", 90.0, 900_000.0)],
    )
    _seed_manifest(tmp_path, {"decode_128": ["rank0_1_ascend_pt"]})
    payload = distill_light(tmp_path, 1)
    assert payload is not None
    assert payload["top_n"] == []
    assert any("全部 rank 被 manifest 判截断" in line for line in payload["notes"])


def test_missing_manifest_applies_no_filter_and_notes(tmp_path):
    """manifest 缺席＝截断过滤未适用（rank 选择退化为排序首个），落披露
    而非静默。"""
    _seed_rank(
        tmp_path,
        "decode_128",
        "rank0_1_ascend_pt",
        summary_rows=[_summary_row("Rank0Op", 20.0, 200_000.0)],
    )
    _seed_rank(
        tmp_path,
        "decode_128",
        "rank1_2_ascend_pt",
        summary_rows=[_summary_row("Rank1Op", 21.0, 210_000.0)],
    )
    payload = distill_light(tmp_path, 1)
    assert payload is not None
    by_name = {entry["name"]: entry for entry in payload["top_n"]}
    assert "Rank0Op" in by_name, "无 manifest 时取排序首个 rank"
    assert "Rank1Op" not in by_name
    assert any("无 profile_manifest.json" in line for line in payload["notes"])


def test_timeline_only_load_reports_the_absence(tmp_path):
    """负载在场而材料不可读：载荷仍返回（在场与可读两事实分家）、top_n 诚实
    空、缺失面逐项进 notes——降级不阻塞相位。"""
    _seed_rank(tmp_path, "prefill_2048", "rank0_1_ascend_pt")
    payload = distill_light(tmp_path, 1)
    assert payload is not None
    assert payload["mode"] == "lightweight"
    assert payload["top_n"] == []
    joined = "\n".join(payload["notes"])
    assert "op_shape_topn.csv" in joined
    assert "kernel_details.csv" in joined


def test_no_profiling_material_returns_none(tmp_path):
    """无采集负载目录可读＝降级信号 None（材料不在场，G 步照走原料）。"""
    (tmp_path / "round-1").mkdir(parents=True)
    assert distill_light(tmp_path, 1) is None
    (tmp_path / "round-1" / "profiling").mkdir()
    assert distill_light(tmp_path, 1) is None, "空 profiling 目录＝无负载"


def test_top_n_is_capped_at_twenty(tmp_path):
    """Top-N 帽：条目按占比降序截断于 LIGHT_TOP_N——宽进严出，排序归 G。"""
    _seed_rank(
        tmp_path,
        "decode_128",
        "rank0_1_ascend_pt",
        summary_rows=[
            _summary_row(f"Op{index:02d}", float(50 - index), (50 - index) * 1000.0)
            for index in range(distill.LIGHT_TOP_N + 5)
        ],
    )
    payload = distill_light(tmp_path, 1)
    assert payload is not None
    assert len(payload["top_n"]) == distill.LIGHT_TOP_N
    scores = [entry["score_pct"] for entry in payload["top_n"]]
    assert scores == sorted(scores, reverse=True)
    assert payload["top_n"][0]["name"] == "Op00"
    assert scores[0] != scores[-1]


def test_share_recompute_falls_back_to_durations(tmp_path):
    """Share(%) 列缺席/坏值时按 Duration 全行重算——同文件同分母，不与列头
    分享混账。"""
    output = _seed_rank(tmp_path, "decode_128", "rank0_1_ascend_pt")
    _write_csv(
        output / "op_shape_topn.csv",
        _SUMMARY_HEADER,
        [
            ["GroupedMatmul", "2x4096", 10, 300_000.0, "not-a-number", 30_000.0],
            ["MatMulV2", "2x4096", 10, 100_000.0, "also-bad", 10_000.0],
        ],
    )
    payload = distill_light(tmp_path, 1)
    assert payload is not None
    scores = {entry["name"]: entry["score_pct"] for entry in payload["top_n"]}
    assert scores["GroupedMatmul"] == 75.0
    assert scores["MatMulV2"] == 25.0


def test_cross_load_merge_takes_the_dominant_face(tmp_path):
    """跨负载合池取最高面，evidence 逐负载全收——判读者须看到每个负载各自
    的读数，不是只有最大值。"""
    _seed_rank(
        tmp_path,
        "decode_128",
        "rank0_1_ascend_pt",
        summary_rows=[_summary_row("GroupedMatmul", 29.93, 299_300.0)],
    )
    _seed_rank(
        tmp_path,
        "prefill_2048",
        "rank0_9_ascend_pt",
        summary_rows=[_summary_row("GroupedMatmul", 39.42, 394_200.0)],
    )
    payload = distill_light(tmp_path, 1)
    assert payload is not None
    entry = payload["top_n"][0]
    assert entry["name"] == "GroupedMatmul"
    assert entry["score_pct"] == 39.42
    assert len(entry["evidence"]) == 2
    assert any("decode_128" in line for line in entry["evidence"])
    assert any("prefill_2048" in line for line in entry["evidence"])


# ------------------------------------------------ S3e 钉位 ①(c)：多源同池
# 「多源同池须两处都读」——G 侧归因采集落 round-N/profiling/、Q 轮复验采集落
# round-N/e2e/profiling/（collect 的 scope 分流），E′ 读侧两处都读合池。e2e 侧
# 无独立 manifest（validate 只扫 G 侧）：截断过滤不适用、rank 选择退化为排序
# 首个，落披露不静默。


def test_e2e_recollected_material_joins_the_pool(tmp_path):
    """多源合池：G 侧与 Q 轮复采同轮同负载名，两处读数都进池、evidence 带
    ``scope:`` 前缀可溯源；跨源合池取最高面＝排行机制面不变。e2e 侧无独立
    manifest 的边界进 notes 披露（不静默）。"""
    _seed_rank(
        tmp_path,
        "decode_128",
        "rank0_1_ascend_pt",
        summary_rows=[_summary_row("GSideOp", 30.0, 300_000.0)],
    )
    _seed_rank(
        tmp_path,
        "decode_128",
        "rank0_7_ascend_pt",
        summary_rows=[_summary_row("QSideOp", 50.0, 500_000.0)],
        scope="e2e",
    )
    payload = distill_light(tmp_path, 1)
    assert payload is not None
    by_name = {entry["name"]: entry for entry in payload["top_n"]}
    assert {"GSideOp", "QSideOp"} <= set(by_name), "两源同池"
    assert "attribution:decode_128·rank0_1_ascend_pt" in by_name["GSideOp"]["evidence"][0], (
        "G 侧读数带 attribution 前缀可溯源"
    )
    assert "e2e:decode_128·rank0_7_ascend_pt" in by_name["QSideOp"]["evidence"][0], (
        "复采读数带 e2e 前缀可溯源"
    )
    assert payload["top_n"][0]["name"] == "QSideOp", "跨源合池取最高面"
    assert any(
        "复采侧无独立 manifest" in line for line in payload["notes"]
    ), "e2e 侧 manifest 缺席落披露"


def test_e2e_recollection_invalidates_the_fingerprint(tmp_path):
    """复采入指纹才触发重蒸（钉位 ①(c) 第一面的机械面）：Q 轮 E2E 复采落
    ``e2e/profiling/``，不入指纹则复采不触发重蒸＝复采材料永久搁浅。栈变必
    重跑——重蒸把复采读数带进先验。"""
    _seed_rank(
        tmp_path,
        "decode_128",
        "rank0_9_ascend_pt",
        summary_rows=[_summary_row("OldTop", 40.0, 400_000.0)],
    )
    assert distill.refresh_neutral(tmp_path, 1) is not None
    assert distill.neutral_is_fresh(tmp_path, 1) is True
    _seed_rank(
        tmp_path,
        "decode_128",
        "rank0_7_ascend_pt",
        summary_rows=[_summary_row("QSideOp", 60.0, 600_000.0)],
        scope="e2e",
    )
    assert distill.neutral_is_fresh(tmp_path, 1) is False, (
        "复采集身份变＝指纹变（bases 按 scope 嵌套、e2e 侧入指纹）"
    )
    assert distill.refresh_neutral(tmp_path, 1) is not None
    stored = distill.read_neutral(tmp_path, 1)
    names = [entry["name"] for entry in stored["top_n"]]
    assert "QSideOp" in names, "重蒸把复采读数带进先验"
    assert stored["stack_fingerprint"]["bases"]["e2e"]["decode_128"] == [
        "rank0_7_ascend_pt"
    ]


def test_e2e_side_is_not_filtered_by_the_g_side_truncation(tmp_path):
    """G 侧截断名单不波及 e2e 同负载名（跨采集判定不适用）：manifest 判的是
    G 侧那次采集的 rank；e2e 侧无独立 manifest＝无过滤，读数照入池。G 侧全
    rank 判截断时按既有纪律整体摘出、留披露。"""
    _seed_rank(
        tmp_path,
        "decode_128",
        "rank0_1_ascend_pt",
        summary_rows=[_summary_row("GOp", 80.0, 800_000.0)],
    )
    _seed_rank(
        tmp_path,
        "decode_128",
        "rank0_7_ascend_pt",
        summary_rows=[_summary_row("QOp", 50.0, 500_000.0)],
        scope="e2e",
    )
    _seed_manifest(tmp_path, {"decode_128": ["rank0_1_ascend_pt"]})
    payload = distill_light(tmp_path, 1)
    assert payload is not None
    names = [entry["name"] for entry in payload["top_n"]]
    assert "GOp" not in names, "G 侧全 rank 判截断＝该次采集整体摘出"
    assert "QOp" in names, "截断名单不跨采集波及 e2e 侧"
    joined = "\n".join(payload["notes"])
    assert "attribution:decode_128: 全部 rank 被 manifest 判截断" in joined
    assert not any(
        "e2e:decode_128" in line and "截断" in line for line in payload["notes"]
    ), "e2e 侧无截断处置面（无 manifest＝无过滤）"


def test_e2e_only_material_still_distills(tmp_path):
    """单源在场也是材料在场：G 侧整轮缺席（如 ROLLBACK 轮后只补了复采）、
    只剩 e2e 侧读数时轻量档照蒸——降级信号 None 只属于「两处都无负载」。"""
    _seed_rank(
        tmp_path,
        "decode_128",
        "rank0_7_ascend_pt",
        summary_rows=[_summary_row("QOnlyOp", 45.0, 450_000.0)],
        scope="e2e",
    )
    payload = distill_light(tmp_path, 1)
    assert payload is not None, "e2e 单源在场≠材料缺席"
    assert [entry["name"] for entry in payload["top_n"]] == ["QOnlyOp"]
    path = distill.write_neutral(tmp_path, 1, payload)
    stored = distill.read_neutral(tmp_path, 1)
    assert stored["stack_fingerprint"]["bases"]["attribution"] == {}
    assert stored["stack_fingerprint"]["bases"]["e2e"] == {
        "decode_128": ["rank0_7_ascend_pt"]
    }
    assert path.is_file()


# ------------------------------------------------------------ S3b 落盘与指纹门


def test_write_neutral_composes_fingerprint_and_passes_the_gate(tmp_path):
    """落盘＝组入栈指纹＋过 S1-6 词表门；位置＝run 级共享位
    hotspots_neutral.json（S3f 起，与老 candidates 文件分名并存、互不替代；
    **写侧不回写轮私有旧位**）。"""
    _seed_rank(
        tmp_path,
        "decode_128",
        "rank0_1_ascend_pt",
        summary_rows=[_summary_row("GroupedMatmul", 40.0, 400_000.0)],
    )
    payload = distill_light(tmp_path, 1)
    assert payload is not None
    path = distill.write_neutral(tmp_path, 1, payload)
    assert path == tmp_path / "hotspots_neutral.json"
    assert path.is_file()
    stored = distill.read_neutral(tmp_path, 1)
    assert stored is not None
    fingerprint = stored["stack_fingerprint"]
    assert fingerprint["round_no"] == 1
    assert fingerprint["code_id"], "代码身份在指纹内"
    assert fingerprint["bases"] == {
        "attribution": {"decode_128": ["rank0_1_ascend_pt"]},
        "e2e": {},
    }, "多源嵌套（S3e 钉位 ①(c)）：两处位置各列排行基名单"
    assert fingerprint["manifest"] is False, "无 manifest 诚实记录（缺席不冒充在场）"
    assert schema.validate_hotspots_neutral(stored, path="check") == []
    assert not (tmp_path / "round-1" / "hotspots.json").exists(), (
        "老 candidates 文件位不被新文件占据"
    )
    assert not (tmp_path / "round-1" / "hotspots_neutral.json").exists(), (
        "写侧只写共享位，不回写轮私有旧位"
    )


def test_refresh_neutral_skips_on_same_fingerprint(tmp_path, monkeypatch):
    """指纹门：同指纹不重跑——distill_light 再被调即红（幂等门的行为面）。"""
    _seed_rank(
        tmp_path,
        "decode_128",
        "rank0_1_ascend_pt",
        summary_rows=[_summary_row("GroupedMatmul", 40.0, 400_000.0)],
    )
    path = distill.refresh_neutral(tmp_path, 1)
    assert path is not None and path.is_file()
    before = path.read_bytes()

    def _must_not_run(*args, **kwargs):
        raise AssertionError("同指纹不得重蒸")

    monkeypatch.setattr(distill, "distill_light", _must_not_run)
    again = distill.refresh_neutral(tmp_path, 1)
    assert again == path
    assert path.read_bytes() == before


def test_stack_change_forces_a_redistill(tmp_path):
    """指纹门：栈变（换采集）必重跑——新 rank 目录名内嵌 pid＋时间戳，
    采集身份变即指纹变；重蒸以新主 rank 为排行依据。"""
    _seed_rank(
        tmp_path,
        "decode_128",
        "rank0_9_ascend_pt",
        summary_rows=[_summary_row("OldTop", 40.0, 400_000.0)],
    )
    assert distill.refresh_neutral(tmp_path, 1) is not None
    _seed_rank(
        tmp_path,
        "decode_128",
        "rank0_8_ascend_pt",
        summary_rows=[_summary_row("NewTop", 60.0, 600_000.0)],
    )
    assert distill.neutral_is_fresh(tmp_path, 1) is False, "采集身份变必不新鲜"
    assert distill.refresh_neutral(tmp_path, 1) is not None
    stored = distill.read_neutral(tmp_path, 1)
    names = [entry["name"] for entry in stored["top_n"]]
    assert "NewTop" in names, "重蒸以新主 rank（排序首个）为排行依据"
    assert stored["stack_fingerprint"]["bases"]["attribution"]["decode_128"] == [
        "rank0_8_ascend_pt",
        "rank0_9_ascend_pt",
    ]


def test_code_change_invalidates_freshness(tmp_path, monkeypatch):
    """指纹门：代码身份变必不新鲜（codeid.compute 进程内身份进栈指纹）。"""
    _seed_rank(
        tmp_path,
        "decode_128",
        "rank0_1_ascend_pt",
        summary_rows=[_summary_row("Op", 40.0, 400_000.0)],
    )
    monkeypatch.setattr(
        codeid, "_CACHE", {"code_id": "aaaa0000aaaa0000", "package": "x", "files": 1, "bytes": 1}
    )
    assert distill.refresh_neutral(tmp_path, 1) is not None
    assert distill.neutral_is_fresh(tmp_path, 1) is True
    monkeypatch.setattr(
        codeid, "_CACHE", {"code_id": "bbbb1111bbbb1111", "package": "x", "files": 1, "bytes": 1}
    )
    assert distill.neutral_is_fresh(tmp_path, 1) is False, "栈变必重跑——代码轴"


def test_write_neutral_refuses_illegal_top_level_fields(tmp_path):
    """词表门在写侧：顶层词表封闭（S1-6），非法顶层键拒绝落盘。"""
    payload = {
        "mode": "lightweight",
        "top_n": [],
        "notes": [],
        "candidates": [],
    }
    with pytest.raises(ValueError) as excinfo:
        distill.write_neutral(tmp_path, 1, payload)
    assert "candidates" in str(excinfo.value)
    assert not (tmp_path / "hotspots_neutral.json").exists()


def test_write_neutral_refuses_dsl_outside_the_vocabulary(tmp_path):
    """词表门在写侧：条目 dsl 过 CANDIDATE_DSL_VALUES，词表外值拒绝落盘。"""
    payload = {
        "mode": "lightweight",
        "top_n": [
            {"name": "Op", "score_pct": 1.0, "evidence": ["x"], "dsl": "not-a-dsl"}
        ],
        "notes": [],
    }
    with pytest.raises(ValueError) as excinfo:
        distill.write_neutral(tmp_path, 1, payload)
    assert "not-a-dsl" in str(excinfo.value)
    assert not (tmp_path / "hotspots_neutral.json").exists()


def test_read_neutral_treats_corrupt_files_as_absent(tmp_path):
    """读侧同样过门：坏 JSON／schema 违规件不装作新鲜证据（视为无证据交
    重蒸）。共享位（S3f 正位）与轮私有旧位（v0 回退面）各测一遍——两个
    读位同一道门。"""
    shared = tmp_path / "hotspots_neutral.json"
    shared.write_text("{ not json", encoding="utf-8")
    assert distill.read_neutral(tmp_path, 1) is None
    shared.write_text(
        json.dumps({"mode": "lightweight", "top_n": []}), encoding="utf-8"
    )
    assert distill.read_neutral(tmp_path, 1) is None, "缺 stack_fingerprint＝过不了门"
    assert distill.neutral_is_fresh(tmp_path, 1) is False

    # v0 回退面（轮私有旧位）同一道门：共享位缺席时坏旧位件同样不装证据
    shared.unlink()
    legacy = tmp_path / "round-1" / "hotspots_neutral.json"
    legacy.parent.mkdir(parents=True)
    legacy.write_text("{ not json", encoding="utf-8")
    assert distill.read_neutral(tmp_path, 1) is None
    legacy.write_text(
        json.dumps({"mode": "lightweight", "top_n": []}), encoding="utf-8"
    )
    assert distill.read_neutral(tmp_path, 1) is None
    assert distill.neutral_is_fresh(tmp_path, 1) is False


def test_refresh_neutral_without_material_leaves_no_file(tmp_path):
    """材料不在场＝None、不写不删——降级不阻塞相位，也无文件冒充证据。"""
    (tmp_path / "round-1").mkdir()
    assert distill.refresh_neutral(tmp_path, 1) is None
    assert not (tmp_path / "hotspots_neutral.json").exists()
    assert not (tmp_path / "round-1" / "hotspots_neutral.json").exists()


def test_shared_position_reads_the_legacy_fallback(tmp_path):
    """v0 读时兼容（S3f）：共享位缺席而轮私有旧位在场（迁移纪元前的存量
    run、或未经装载面走链的直接读），读侧照常拿到证据；新鲜度对账照指纹走，
    位置无关。"""
    _seed_rank(
        tmp_path,
        "decode_128",
        "rank0_1_ascend_pt",
        summary_rows=[_summary_row("GroupedMatmul", 40.0, 400_000.0)],
    )
    # 直接写旧位（模拟 v0 盘面：迁移链没跑过的存量形态）
    payload = distill_light(tmp_path, 1)
    legacy_rel = distill._legacy_neutral_rel(1)  # noqa: SLF001 - 契约面：旧位形态被钉
    target = tmp_path / legacy_rel
    target.parent.mkdir(parents=True, exist_ok=True)
    composed = dict(payload)
    composed["stack_fingerprint"] = distill.stack_fingerprint(tmp_path, 1)
    target.write_text(json.dumps(composed), encoding="utf-8")

    stored = distill.read_neutral(tmp_path, 1)
    assert stored is not None and stored["top_n"], "旧位证据经回退面读到"
    assert distill.neutral_is_fresh(tmp_path, 1) is True, "新鲜度照指纹、与位置无关"
    # reuse 分支回报**现居**路径＝旧位（文件在哪就报哪，不指空位）
    path, action, _ = distill.refresh_neutral_detailed(tmp_path, 1)
    assert action == "reuse"
    assert path == target


def test_shared_position_wins_over_the_legacy_copy(tmp_path):
    """位置序：共享位在场优先于旧位——两件并存（迁移后被新代码重蒸的形态）
    时读共享位；``neutral_path`` 与 :func:`read_neutral` 同一位置序。"""
    _seed_rank(
        tmp_path,
        "decode_128",
        "rank0_1_ascend_pt",
        summary_rows=[_summary_row("NewTop", 60.0, 600_000.0)],
    )
    distill.refresh_neutral(tmp_path, 1)  # 写共享位
    legacy = tmp_path / distill._legacy_neutral_rel(1)  # noqa: SLF001 - 契约面
    legacy.parent.mkdir(parents=True, exist_ok=True)
    legacy.write_text(
        json.dumps(
            {
                "mode": "lightweight",
                "top_n": [{"name": "OldTop", "score_pct": 1.0, "evidence": ["旧件"]}],
                "notes": [],
                "stack_fingerprint": distill.stack_fingerprint(tmp_path, 1),
            }
        ),
        encoding="utf-8",
    )
    stored = distill.read_neutral(tmp_path, 1)
    assert stored["top_n"][0]["name"] == "NewTop", "共享位优先"
    assert distill.neutral_path(tmp_path, 1) == tmp_path / "hotspots_neutral.json"


def test_shared_prior_carries_across_the_round_shift(tmp_path):
    """跨轮共享（S3f 的存在理由）：换轮后新轮无采集（换候选边不走 PROFILE），
    维持动作判 absent **不删不写**——旧轮的共享先验原样留在共享位，新轮的
    G 步照读它（共享先验是新轮唯一的结构先验来源，§5.2 乱序兜底）。"""
    _seed_rank(
        tmp_path,
        "decode_128",
        "rank0_1_ascend_pt",
        summary_rows=[_summary_row("GroupedMatmul", 40.0, 400_000.0)],
    )
    distill.refresh_neutral(tmp_path, 1)
    shared = tmp_path / "hotspots_neutral.json"
    before = shared.read_bytes()

    # 换轮到 round-2：无采集材料 → absent（不写不删），旧件原样承接
    path, action, payload = distill.refresh_neutral_detailed(tmp_path, 2)
    assert action == "absent"
    assert path is None and payload is None
    assert shared.read_bytes() == before, "旧轮先验原样留在共享位"
    stored = distill.read_neutral(tmp_path, 2)
    assert stored is not None and stored["top_n"], "新轮照读旧轮先验（结转）"
    # 新鲜度对账照实判 False（round_no 在指纹里）——先验在场是一回事，
    # 「蒸自当前轮」是另一回事，判读面不得混同
    assert distill.neutral_is_fresh(tmp_path, 2) is False


# --------------------------------------------------- S3c 维持动作三态（协调器记账面）


def test_refresh_neutral_detailed_reports_the_action(tmp_path):
    """S3c：``refresh_neutral_detailed`` 三态——协调器（与 S3e 各 hook）只在
    ``"distilled"`` 上记账，幂等 tick 不刷事件流。``refresh_neutral`` 是它的
    薄壳（路径形态），行为面由既有指纹门用例覆盖。"""
    _seed_rank(
        tmp_path,
        "decode_128",
        "rank0_1_ascend_pt",
        summary_rows=[_summary_row("MatMul", 40.0, 400_000.0)],
    )

    # 首次：无在盘件 → distilled，载荷在手（mode/top_n 供事件 payload 用）
    path, action, payload = distill.refresh_neutral_detailed(tmp_path, 1)
    assert action == "distilled"
    assert path is not None and path.is_file()
    assert payload is not None
    assert payload["mode"] == "lightweight"
    assert payload["top_n"] and payload["top_n"][0]["name"] == "MatMul"

    # 同指纹再跑：reuse——路径不变、载荷＝在盘内容、不重蒸
    path2, action2, payload2 = distill.refresh_neutral_detailed(tmp_path, 1)
    assert action2 == "reuse"
    assert path2 == path
    assert payload2 is not None
    assert payload2["top_n"][0]["name"] == "MatMul"

    # 无材料的轮：absent——路径与载荷均 None、不写不删。共享位件（S3f 起 run
    # 级）是 round-1 蒸馏的合法在场物，absent 的不变量是「不碰它」而非「不在
    # 场」；旧轮私有位同样不得被写入。
    shared_before = (tmp_path / "hotspots_neutral.json").read_bytes()
    path3, action3, payload3 = distill.refresh_neutral_detailed(tmp_path, 2)
    assert action3 == "absent"
    assert path3 is None and payload3 is None
    assert (tmp_path / "hotspots_neutral.json").read_bytes() == shared_before
    assert not (tmp_path / "round-2" / "hotspots_neutral.json").exists()

    # 薄壳形态不破：refresh_neutral 只取路径
    assert distill.refresh_neutral(tmp_path, 1) == path


# ------------------------------------------------ S3d 全量档执行器（analyst 咨询）


def _full_deps(tmp_path: Path) -> tuple[ExecutorDeps, Path]:
    """出：``(deps, run_dir)``——全量档执行器的最简依赖（只走落盘链，
    无脚本、无服务）。"""
    run_dir = tmp_path / "tuner-demo"
    run_dir.mkdir()
    return ExecutorDeps(run_dir=run_dir), run_dir


def _full_context(params: dict[str, object] | None = None) -> RunnerContext:
    """出：``attribution.distill`` 任务的执行上下文（params 缺省为空）。"""
    task = Task(
        task_id="t1",
        kind="attribution.distill",
        params=params or {},
        round_no=1,
    )
    return RunnerContext(task=task, run_dir=Path("."), extra={})


def test_distill_full_writes_the_full_tier_product(tmp_path):
    """全量档成功路径：提案落成 mode=full 的中性文件——档别由执行器定
    （提案方自报的 mode 不采信）、栈指纹由 write_neutral 单源组、条目
    原样落盘（不排序、不裁剪、不赋 dsl，条目内未知键容忍）。"""
    deps, run_dir = _full_deps(tmp_path)
    entries = [
        {
            "name": "GroupedMatmul",
            "score_pct": 39.42,
            "evidence": ["prefill_2048·rank0_9_ascend_pt: 时间线级聚合 39.42%"],
            "detail": "跨负载多 shape 归并",  # 条目内未知键＝域细节在条目内生长
        },
        {
            "name": "hcom_all_reduce",
            "score_pct": 20.0,
            "evidence": ["decode_128·rank0: step_trace_time.csv 通信段 20%"],
        },
    ]
    result = distill_full(
        _full_context(
            {
                "top_n": entries,
                "notes": [
                    "读了 step_trace_time.csv 与 communication_matrix.json",
                    "分母＝整步墙钟；无算子级 CSV 的形态没读到",
                ],
                "round_no": 2,
                "mode": "lightweight",  # 档别是控制面的记账，提案方自报不采信
                "stack_fingerprint": {"forged": True},  # 指纹由写侧单源组，同上
            }
        ),
        deps,
    )
    assert result.ok
    rel = distill.neutral_rel()
    assert result.artifacts == [{"path": rel, "type": "hotspots_neutral"}]
    assert result.metrics == {"mode": "full", "top_n": 2}
    stored = distill.read_neutral(run_dir, 2)
    assert stored is not None
    assert stored["mode"] == "full"
    assert schema.validate_hotspots_neutral(stored, path=rel) == []
    assert stored["stack_fingerprint"] == distill.stack_fingerprint(run_dir, 2), (
        "指纹＝「证据站在哪个栈上」的对账面，写侧单源组"
    )
    names = [entry["name"] for entry in stored["top_n"]]
    assert names == ["GroupedMatmul", "hcom_all_reduce"], "原样落盘不排序"
    assert stored["top_n"][0]["detail"] == "跨负载多 shape 归并"
    assert all("dsl" not in entry for entry in stored["top_n"]), "不赋 dsl——判断权留 G"


def test_distill_full_zero_hits_is_a_valid_delivery(tmp_path):
    """零命中是合法结论不是缺件：空 top_n 照落 mode=full（G 据披露判读）。"""
    deps, run_dir = _full_deps(tmp_path)
    result = distill_full(
        _full_context({"top_n": [], "notes": ["时间线级件在场但未析出热点"]}),
        deps,
    )
    assert result.ok
    assert result.metrics == {"mode": "full", "top_n": 0}
    stored = distill.read_neutral(run_dir, 1)
    assert stored is not None
    assert stored["mode"] == "full"
    assert stored["top_n"] == []
    assert schema.validate_hotspots_neutral(stored, path=distill.neutral_rel()) == []


def test_distill_full_rejects_missing_top_n_without_writing(tmp_path):
    """top_n 缺席＝契约拒收（零命中也须给空列表），不落盘。"""
    deps, run_dir = _full_deps(tmp_path)
    result = distill_full(_full_context({"notes": ["方法：读了全部件"]}), deps)
    assert result.status == "failed"
    assert result.error_class == ERROR_CONTRACT
    assert "零命中也须给空列表" in result.error
    assert not (run_dir / "hotspots_neutral.json").exists()


def test_distill_full_translates_gate_rejection_to_contract_failure(tmp_path):
    """词表门的 ValueError 翻译成整提案拒收：契约违规不落盘、错误逐条回给
    提案方——照着改可重提。"""
    deps, run_dir = _full_deps(tmp_path)
    result = distill_full(
        _full_context(
            {
                "top_n": [
                    {
                        "name": "GroupedMatmul",
                        "score_pct": 39.42,
                        # evidence 缺席＝门违规（证据引用是交付物的骨架）
                    }
                ],
                "notes": ["读了 step_trace_time.csv"],
            }
        ),
        deps,
    )
    assert result.status == "failed"
    assert result.error_class == ERROR_CONTRACT
    assert "契约违规" in result.error and "未落盘" in result.error
    assert "evidence" in result.error, "门的逐条错误透传给提案方"
    assert not (run_dir / "hotspots_neutral.json").exists()


@pytest.mark.parametrize(
    "notes",
    [
        "方法：合池两份 CSV",  # 不是列表
        ["方法：合池两份 CSV", "   "],  # 空白串＝没有信息的披露
        [42],  # 非字符串
    ],
)
def test_distill_full_rejects_bad_notes_shape(tmp_path, notes):
    """notes 形状违规＝契约拒收：披露是判读者核对方法的依据，缺席或空转的
    披露都是黑箱先验。"""
    deps, run_dir = _full_deps(tmp_path)
    result = distill_full(
        _full_context({"top_n": [], "notes": notes}),
        deps,
    )
    assert result.status == "failed"
    assert result.error_class == ERROR_CONTRACT
    assert "notes" in result.error
    assert not (run_dir / "hotspots_neutral.json").exists()


def test_register_exposes_only_the_full_tier_action(tmp_path):
    """注册表面：只有 ``attribution.distill``（全量档）一个动作——轻量档由
    协调器 tick 头直调，进注册表反而会给它开一条提案旁路。"""
    deps, run_dir = _full_deps(tmp_path)
    registry = ExecutorRegistry()
    distill.register(registry, deps)
    assert registry.kinds() == ["attribution.distill"]
    executor = registry.get("attribution.distill")
    assert executor is not None
    result = executor(
        _full_context({"top_n": [], "notes": ["时间线级判读"]})
    )
    assert result.ok
    assert (run_dir / "hotspots_neutral.json").is_file()
