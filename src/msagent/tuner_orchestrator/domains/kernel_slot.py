"""KERNEL 槽位边界（脊柱侧唯一耦合面）的入口件：kernel brief 物化。

边界三件中的 entry 在此落：跨外层进 KERNEL（PRELUDE 首入／域链 reloop
重入）时装配并物化 kernel brief——brief 生成成功即入槽（fail-closed：
装配失败＝具名停车，不带半份接口进槽）。drive 归实现自决（实现 A＝tick
循环照旧跑内层机）；exit＝kernel_result 物化（内部终态→契约 result 的
adapter 映射，随其件落）。

brief 复用黑盒契约的十段生成器（KERNEL 特化：``resource_grant`` 恒
``null``＝提议型分型——进程内实现不授资源、脊柱量具即其测量面；
``slot=KERNEL``；``entry=first|reloop``；工作区＝``kernel/c{cycle}-
r{slot_round}`` 树、交卷件名 kernel_result.json）。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from msagent.tuner_orchestrator.domains import brief as dbrief
from msagent.tuner_orchestrator.state.decision import declared_goal_pct

__all__ = [
    "KERNEL_RESULT_NAME",
    "materialize_kernel_brief",
]

KERNEL_RESULT_NAME = "kernel_result.json"

# 无墙钟预算 run 的接口面缺省窗（与域槽位租约缺省同款）；实现 A 进程内
# 不受此限（预算由 tick 循环另掌），此值供接口对账与实现 B 换入时承接。
_DEFAULT_WINDOW_S = 14400


def _json_or_none(path: Path) -> Any:
    """出：JSON 解析结果；文件缺席/坏件＝None（装配层按缺关键面处置）。"""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _latest_round_file(run_dir: Path, name: str) -> Path | None:
    """出：run 目录里轮键控产物的最新一份（round-N/<name> 取 N 最大者在场者）。"""
    best: Path | None = None
    best_round = -1
    for candidate in run_dir.glob(f"round-*/{name}"):
        parts = candidate.parent.name.rsplit("-", 1)
        if len(parts) != 2 or not parts[1].isdigit() or not candidate.is_file():
            continue
        round_no = int(parts[1])
        if round_no > best_round:
            best, best_round = candidate, round_no
    return best


def materialize_kernel_brief(
    *,
    run_dir: Path | str,
    resolved: dict[str, Any],
    params: dict[str, Any],
    macro_cycle: int,
    slot_round: int,
    entry: str,
    code_id: str,
) -> Path:
    """入：``run_dir`` run 根、``resolved`` 已解析配置、``params`` run 级参数、
    ``macro_cycle`` 宏周期号、``slot_round`` 外层槽位轮、``entry`` 调用形态
    （first/reloop）、``code_id`` 码面指纹。出：kernel brief 落盘路径。

    装配 fail-closed：基线读数/噪声带/模型身份等单源缺关键面时
    :class:`ValueError`（与域槽位 brief 同款——校验器会拒的件，生成器
    就不该吐出来）；调用方据此具名停车。
    """
    run_dir = Path(run_dir)
    perf = _json_or_none(run_dir / "baseline" / "e2e" / "perf_summary.json") or {}
    baseline_median = perf.get("throughput_median")
    noise_band = perf.get("noise_band_pct")
    if not isinstance(baseline_median, (int, float)) or isinstance(
        baseline_median, bool
    ):
        raise ValueError(
            "baseline/e2e/perf_summary.json 缺 throughput_median——KERNEL brief 的"
            "基线读数单源不齐，量具参照系不能装糊涂"
        )
    if not isinstance(noise_band, (int, float)) or isinstance(noise_band, bool):
        raise ValueError(
            "baseline/e2e/perf_summary.json 缺 noise_band_pct——KERNEL brief 的"
            "噪声带单源不齐"
        )

    # 硬件面：健康快照的设备名（与域槽位同源同款；快照缺席＝unknown）
    npu_type = "unknown"
    health = _json_or_none(run_dir / "state" / "health.json") or {}
    latest = health.get("latest")
    if isinstance(latest, dict):
        values = latest.get("values")
        if isinstance(values, dict) and isinstance(values.get("npu_devices"), list):
            devices = values["npu_devices"]
            if devices and isinstance(devices[0], dict) and devices[0].get("name"):
                npu_type = str(devices[0]["name"])

    # run 级增量目标折算成轴判式（未声明＝None＝判式回落「打过基线读数」）
    goal_pct = declared_goal_pct(_json_or_none(run_dir / "baseline" / "baseline.json"))
    user_goal = None
    if goal_pct is not None:
        user_goal = (
            dbrief.DEFAULT_MAXIMIZE_AXIS,
            ">",
            float(baseline_median) * (1.0 + goal_pct / 100.0),
        )

    # 首入读侧＝PRELUDE 原始画像产物族由 read_only_extras 承载：热点中性件
    # （E′ 蒸馏产物）在场则带上；缺席不臆造。重入形态的 shared_evidence
    # 增面（上一轮本槽位 result 等）随重入形态件落。
    read_only_extras: list[str] = []
    neutral = _latest_round_file(run_dir, "hotspots_neutral.json")
    if neutral is not None:
        read_only_extras.append(str(neutral))

    budget_minutes = params.get("budget_minutes")
    window_s = (
        int(float(budget_minutes) * 60)
        if isinstance(budget_minutes, (int, float))
        and not isinstance(budget_minutes, bool)
        else _DEFAULT_WINDOW_S
    )

    sources = dbrief.DomainBriefSources(
        run_dir=str(run_dir),
        slot=dbrief.KERNEL_SLOT,
        macro_cycle=int(macro_cycle),
        round_no=int(slot_round),
        resolved=resolved,
        env_versions=_json_or_none(run_dir / "baseline" / "env_versions.json") or {},
        npu_type=npu_type,
        baseline_metrics={
            dbrief.DEFAULT_MAXIMIZE_AXIS: float(baseline_median)
        },
        noise_band_pct=float(noise_band),
        deadline_wall_clock_s=window_s,
        max_turns=int(params.get("agent_max_turns") or 120),
        code_id=str(code_id or ""),
        user_goal=user_goal,
        read_only_extras=tuple(read_only_extras),
        entry=entry,
        result_name=KERNEL_RESULT_NAME,
    )
    brief = dbrief.build_domain_brief(sources)
    workspace = dbrief.kernel_round_dir(run_dir, int(macro_cycle), int(slot_round))
    workspace.mkdir(parents=True, exist_ok=True)
    path = workspace / "kernel_brief.json"
    path.write_text(
        json.dumps(brief, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return path
