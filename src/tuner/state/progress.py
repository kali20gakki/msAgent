"""进度账（run 根 state.json 顶层 ``stages`` 数组）：按 phase 生命周期组织
的进度快照，与 kernel agent 工作区 state.json 的 RoleStateStore 同构。

给前端（Claude Code pane 或任何读 run 目录的东西）的三个事实各归其位：

1. **现在执行到哪个阶段/哪一步**——顶层 ``current_stage``（阶段指针；步骤
   指针 ``current_step`` 归 WorkflowState 的协调器投影写，与本账同住一文件）；
2. **每个阶段的步骤清单**——``stages[]`` 各项的 ``steps`` 子数组：进入阶段
   时从 ``build_catalog()``（handlers.py 解析出的骨架）一次预建全部步骤，
   派发时 ``begin_step`` 置 running，收账时 ``finish_step`` 写
   result/metrics——执行前读者就知道这个阶段一共有哪些步骤；
3. **已完成阶段的总结与读数**——各阶段项的 ``summary``/``metrics``
   （出口时写）。

``stages`` 八项在装载/构造时全部预建（kernel agent 拉起时 initialize() 预建
它的全部 stage 的外层对位物）；阶段条目按生命周期累积：入口 ``enter`` 置
running 并写入步骤清单，执行中 ``begin_step``/``finish_step`` 推进步骤状态
（agent 相位无步骤，走 ``note`` 向阶段项 ``outputs`` 追加事件流），出口
``finish`` 写 ``summary``/``metrics`` 并把未触发步骤标 skipped。

**本文件是有状态的累加器**：``outputs``/``steps`` 是策展过的事实，
无法从事件流重放——resume 时 :meth:`RunProgress.load` 续写；
``events/events.jsonl`` 仍是完整审计日志，两者分工不同。纯标准库，
不 import sdk。
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tuner.state.artifacts import atomic_write_json
from tuner.state.progress_catalog import StepSpec, parse_catalog_file

__all__ = [
    "HOST_FILE",
    "KEY_OF_PHASE",
    "MAX_OUTPUTS",
    "PHASE_CATALOG",
    "RunProgress",
    "build_catalog",
    "output_text",
]

# 进度账（阶段清单/步骤/轮次/读数）写进 run 根 state.json（HOST_FILE）顶层，
# 与 WorkflowState 快照同住一个文件、各写各的键：本模块写
# ``stages``/``current_stage``/``status``/``updated_at`` 四键，快照键
# （contract/phase/current_step/best…）归协调器投影。没有第二落位、没有
# 旧形态回退——历史位（progress 键/state/progress.json）已按裁决删除。
HOST_FILE = "state.json"
# 每 phase 条目保留的 outputs 上限：防长阶段（bench 轮以十分钟计）无界增长。
MAX_OUTPUTS = 50

# phase key 目录：文件 key ↔ 机器相位名（单源）。title 用机器相位名本身——与
# pane 面包屑（SPINE）同一种字，读者从面包屑到步骤组不用换语言。intro 恒空：
# 唯一原生文案就是机器相位名，没有第二套话（中文介绍层已删）。
PHASE_CATALOG: dict[str, dict[str, str]] = {
    "initialization": {
        "phase": "INIT",
        "letter": "A",
        "title": "INIT",
        "intro": "",
    },
    "preflight": {
        "phase": "PREFLIGHT",
        "letter": "B",
        "title": "PREFLIGHT",
        "intro": "",
    },
    "baseline": {
        "phase": "BASELINE",
        "letter": "C+D",
        "title": "BASELINE",
        "intro": "",
    },
    "profile": {
        "phase": "PROFILE",
        "letter": "E",
        "title": "PROFILE",
        "intro": "",
    },
    # quant 是链首槽位（SLOT_CHAIN_ORDER 11-28 起 quant→kernel→hyperparam）：
    # 没有目录条目，``enter(DOMAIN_QUANT)`` 会静默丢弃——盘面既不出现 quant
    # 这一格、``current_stage`` 也停在进入前的相位，读方（pane）只能看到
    # 「还站在 baseline」。它的步骤账走 outputs（agent 相位无 checklist），
    # 出口摘要由 quant agent 自己的 state.json 说，本表不必再给一份。
    "quant": {
        "phase": "DOMAIN_QUANT",
        "letter": "DQ",
        "title": "DOMAIN_QUANT",
        "intro": "",
    },
    "kernel": {
        "phase": "DOMAIN_KERNEL",
        "letter": "E′",
        "title": "KERNEL",
        "intro": "",
    },
    "hyperparam": {
        "phase": "DOMAIN_HYPERPARAM",
        "letter": "DH",
        "title": "DOMAIN_HYPERPARAM",
        "intro": "",
    },
    "final_bench": {
        "phase": "FINAL_BENCH",
        "letter": "FB",
        "title": "FINAL_BENCH",
        "intro": "",
    },
    "close": {
        "phase": "CLOSE",
        "letter": "Z/Y",
        "title": "CLOSE",
        "intro": "",
    },
}

KEY_OF_PHASE: dict[str, str] = {
    spec["phase"]: key for key, spec in PHASE_CATALOG.items()
}


# ---------------------------------------------------------------- 步骤目录


# 步骤名即 msagent 原生任务 kind（handlers.py 派发序里的真名，与
# WorkflowState 的 current_step 同一套词）——没有第二套标题文案，中文
# 文案层已按裁决删除。顺序、轮数等结构事实由 progress_catalog 从
# handlers.py 运行时解析（改派发序不用动本模块）。

# 静态补充项：不走任务派发（AST 解析不到）、但属于步骤目录的 kind。
# close 的终报在 _apply_decision 内联生成，排在服务回收之前完成。
STATIC_EXTRAS: dict[str, list[str]] = {
    "close": ["final_report"]
}

_CATALOG_CACHE: dict[str, list[dict[str, Any]]] | None = None


def build_catalog() -> dict[str, list[dict[str, Any]]]:
    """出：``{phase_key: [checklist 条目...]}``（进程内合成一次）。

    骨架（kind 序列 + 轮数）来自 :func:`progress_catalog.parse_catalog_file`
    对 handlers.py 的解析，步骤名即 kind 原名（无第二套文案），
    ``STATIC_EXTRAS`` 插在最前。agent 相位（kernel/域）不在骨架里，无
    checklist——保持 outputs 事件流账本。
    """
    global _CATALOG_CACHE
    if _CATALOG_CACHE is not None:
        return _CATALOG_CACHE
    catalog: dict[str, list[dict[str, Any]]] = {}
    for phase_key, specs in parse_catalog_file().items():
        items: list[dict[str, Any]] = [
            _fresh_item(key) for key in STATIC_EXTRAS.get(phase_key, [])
        ]
        for spec in specs:
            items.append(_fresh_item(spec.kind, rounds=spec.rounds))
        catalog[phase_key] = items
    _CATALOG_CACHE = catalog
    return catalog


def _fresh_item(key: str, *, rounds: int | None = None) -> dict[str, Any]:
    """一个步骤项的初始态（pending；``id`` 即任务 kind 原名）。
    轮数已知的预展开轮次实例。"""
    item: dict[str, Any] = {
        "id": key,
        "status": "pending",
        "status": "pending",
        "result": None,
        "metrics": None,
        "rounds": rounds,
        "rounds_done": 0,
        "rounds_detail": [],
    }
    if rounds:
        item["rounds_detail"] = [
            {"no": number, "label": None, "status": "pending", "result": None}
            for number in range(1, int(rounds) + 1)
        ]
    return item


def _fresh_checklist(phase_key: str) -> list[dict[str, Any]]:
    """深拷贝目录（state.json 里的 checklist 是可变运行态，不能共享模板）。"""
    import copy

    return copy.deepcopy(build_catalog().get(phase_key, []))


def _reset_checklist(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """重入（BLOCKED 解除回同一 phase）时的账本保留：done 的留着，running
    的回 pending（被打断的那步会重跑）。"""
    out: list[dict[str, Any]] = []
    for item in items:
        held = dict(item)
        if held.get("status") == "running":
            held["status"] = "pending"
        detail: list[dict[str, Any]] = []
        for round_item in held.get("rounds_detail") or []:
            copy_item = dict(round_item)
            if copy_item.get("status") == "running":
                copy_item["status"] = "pending"
            detail.append(copy_item)
        held["rounds_detail"] = detail
        out.append(held)
    return out


def _step_of(checklist: list[dict[str, Any]], kind: str) -> dict[str, Any]:
    """步骤项；没有则动态追加（兜底：目录漏项不丢事件）。"""
    for item in checklist:
        if item.get("id") == kind:
            return item
    item = _fresh_item(kind)
    checklist.append(item)
    return item


def _round_of(
    item: dict[str, Any], round_no: int | None, *, running_first: bool = False
) -> dict[str, Any] | None:
    """轮次实例：有号按号找（bench 的 repeat），无号取串行推进位。

    无号的取位：``begin`` 拿首个 pending（开始新的一轮），``finish`` 优先
    收正在跑的那轮（``running_first``）——begin 置 running 后若 finish
    仍找 pending，就会跳过当前轮把下一轮收了账。无号串行推进按定义
    严格有序。单发步骤为 None。"""
    detail = item.get("rounds_detail")
    detail = detail if isinstance(detail, list) else []
    item["rounds_detail"] = detail
    if round_no is not None:
        for round_item in detail:
            if round_item.get("no") == int(round_no):
                return round_item
        round_item = {"no": int(round_no), "label": None, "status": "pending", "result": None}
        detail.append(round_item)
        detail.sort(key=lambda entry: int(entry.get("no") or 0))
        return round_item
    if running_first:
        for round_item in detail:
            if round_item.get("status") == "running":
                return round_item
    for round_item in detail:
        if round_item.get("status") == "pending":
            return round_item
    return None


def _bump_attempt(target: dict[str, Any]) -> None:
    """重试记账：一次执行从 ``begin`` 起算，``attempt`` 记第几次尝试。

    同一轮失败重派（L4 3-strike 的每一击）累加——pane 上「试了 3 次才熔断」
    是熔断自己的依据，不能被同号重试折叠掉。``running`` 重复 begin 是同一
    次执行（重复调用/进程内重入），不累加；BLOCKED 解除后的重跑沿用已有
    计数继续累加（失败账自解除时刻重起是熔断侧的语义，这里记的是总尝试）。
    """
    if str(target.get("status") or "pending") == "running":
        return
    held = target.get("attempt")
    target["attempt"] = 1 if held is None else int(held) + 1


# ---------------------------------------------------------------- 提取器


def _summarize_initialization(
    run_dir: Path, round_no: int | None
) -> tuple[str, dict[str, Any]]:
    """出口读数：用户声明的延迟 SLO 与预算（``state/intent.json``）。

    吞吐目标（原 ``goal.target_gain_pct``）已随 ``--goal`` 下线（11-25 D5）；
    存量 run 的旧 intent 段读侧忽略，不迁移。
    """
    intent = _read_json(run_dir / "state" / "intent.json") or {}
    slo = intent.get("latency_slo")
    if not isinstance(slo, dict):
        slo = {}
    metrics: dict[str, Any] = {}
    for key in ("ttft_limit_ms", "tpot_limit_ms"):
        value = _num(slo.get(key))
        if value is not None:
            metrics[key] = value
    budget = _num(intent.get("budget_minutes"))
    if budget is not None:
        metrics["budget_minutes"] = budget
    # 意图登记那一行说的是「目标」：前缀点明这是用户声明值，不是量出来的结果
    summary = str(intent.get("user_goal") or "").strip()
    return (f"目标：{summary}" if summary else "目标已登记", metrics)


def _summarize_preflight(
    run_dir: Path, round_no: int | None
) -> tuple[str, dict[str, Any]]:
    """出口读数：无量化指标，summary 带上配置解析与 cannbot 自愈的关键事实。"""
    resolved = _read_json(run_dir / "baseline" / "resolved.json") or {}
    parts: list[str] = []
    report = _read_json(run_dir / "baseline" / "preflight_report.json") or {}
    if isinstance(report, dict) and report.get("cannbot_install_error"):
        first = str(report["cannbot_install_error"]).splitlines()[0].strip()
        parts.append(f"cannbot 自愈失败：{first}")
    elif isinstance(report, dict) and report.get("cannbot_installed_this_run"):
        parts.append(f"cannbot skills 下载完成（{report.get('cannbot_skill_count', '?')} 个）")
    elif isinstance(report, dict) and report.get("cannbot_skills_ok") is True:
        count = report.get("cannbot_skill_count")
        parts.append(f"cannbot {int(count) if count is not None else '?'} skill 在位")
    model = str(resolved.get("model_path") or "").strip()
    if model:
        # 路径可能很长，summary 里取 basename（pane 的行宽有限）；完整路径在
        # resolved.json 里，不丢事实。
        parts.append(Path(model).name)
    port = _num(resolved.get("port"))
    if port is not None:
        parts.append(f"端口 {int(port)}")
    if parts:
        return ("环境就绪：" + " · ".join(parts)), {}
    return "环境就绪：配置解析与环境核对完成", {}


def _summarize_baseline(
    run_dir: Path, round_no: int | None, *, scope: str = "baseline"
) -> tuple[str, dict[str, Any]]:
    """出口读数：基线吞吐、延迟中位（TTFT/TPOT/ITL）、精度一致率。"""
    data = _read_json(run_dir / scope / "baseline.json")
    if data is None:
        return f"基线产物缺席（{scope}/baseline.json）", {}
    metrics: dict[str, Any] = {}
    throughput = _num(data.get("throughput_median"))
    if throughput is not None:
        metrics["throughput_median"] = throughput
    latency = data.get("latency") if isinstance(data.get("latency"), dict) else {}
    for key in ("ttft_median_ms", "tpot_median_ms", "itl_median_ms"):
        value = _num(latency.get(key))
        if value is not None:
            metrics[key] = value
    consistency = _num(data.get("golden_baseline_consistency"))
    gpqa_info = data.get("gpqa") if isinstance(data.get("gpqa"), dict) else {}
    gpqa = _num(gpqa_info.get("accuracy_pct"))
    if gpqa is not None:
        metrics["gpqa_accuracy_pct"] = gpqa
    gpqa_trunc_ratio = _num(gpqa_info.get("truncation_ratio"))
    gpqa_trunc_warn = gpqa_info.get("truncation_warning")
    if gpqa_trunc_ratio is not None and gpqa_trunc_ratio >= 0.05:
        metrics["gpqa_truncation_ratio"] = gpqa_trunc_ratio
    if isinstance(gpqa_trunc_warn, str) and gpqa_trunc_warn.strip():
        metrics["gpqa_truncation_warning"] = gpqa_trunc_warn.strip()
    if consistency is not None:
        metrics["golden_consistency"] = consistency
    band = _num(data.get("noise_band_pct"))
    if band is not None:
        metrics["noise_band_pct"] = band
    # 终测读数（D5/§11）：基线阶段不显示差值，终测阶段显示「vs 基线」
    delta_throughput = drift_pp = rounds_used = None
    within = None
    if scope == "final_bench":
        delta_throughput = _num(data.get("throughput_delta_pct"))
        drift_pp = _num(data.get("accuracy_drift_pp"))
        rounds_used = _num(data.get("accuracy_rounds_used"))
        within = data.get("accuracy_within_threshold")
        if delta_throughput is not None:
            metrics["throughput_delta_pct"] = delta_throughput
        if drift_pp is not None:
            metrics["accuracy_drift_pp"] = drift_pp
        if isinstance(within, bool):
            metrics["accuracy_within_threshold"] = within
        if rounds_used is not None:
            metrics["accuracy_rounds_used"] = rounds_used
    bits: list[str] = []
    if throughput is not None:
        bits.append(f"吞吐 {throughput:g} tok/s")
    if gpqa is not None:
        acc_text = f"精度 {gpqa:g}%"
        if "gpqa_truncation_warning" in metrics or "gpqa_truncation_ratio" in metrics:
            acc_text += "（提醒：5%以上case输出被截断无效，建议提高 aisbench.accuracy_max_out_len）"
        bits.append(acc_text)
    if consistency is not None:
        bits.append(f"精度一致 {consistency * 100:g}%")
    if "ttft_median_ms" in metrics:
        bits.append(f"TTFT {metrics['ttft_median_ms']:g} ms")
    if "tpot_median_ms" in metrics:
        bits.append(f"TPOT {metrics['tpot_median_ms']:g} ms")
    if scope == "final_bench":
        if delta_throughput is not None:
            bits.append(f"吞吐 {delta_throughput:+g}% vs 基线")
        if drift_pp is not None:
            text = f"精度 {drift_pp:+g}pp vs 基线"
            if isinstance(within, bool):
                text += "（闭环）" if within else "（超门限，仅记录）"
            bits.append(text)
    summary = ("终测：" if scope == "final_bench" else "基线：") + " · ".join(bits) \
        if bits else "基线测量完成（无汇总读数）"
    return summary, metrics


def _summarize_profile(
    run_dir: Path, round_no: int | None
) -> tuple[str, dict[str, Any]]:
    """出口读数：热点候选数与首要算子（``round-N/hotspots.json``）。"""
    data: dict[str, Any] | None = None
    if round_no is not None:
        data = _read_json(run_dir / f"round-{int(round_no)}" / "hotspots.json")
    if data is None:
        # 离开时轮号的件缺席（E′ 重画像等形态轮号会漂）——扫全部轮取最新一份。
        latest = _latest_round_file(run_dir, "hotspots.json")
        data = _read_json(latest) if latest is not None else None
    if data is None:
        return "画像产物缺席（round-N/hotspots.json）", {}
    candidates = data.get("candidates")
    candidates = candidates if isinstance(candidates, list) else []
    scored: list[tuple[float, str]] = []
    names: list[str] = []
    for item in candidates:
        if not isinstance(item, dict):
            continue
        name = str(item.get("op") or "").strip()
        if not name:
            continue
        names.append(name)
        score = _num(item.get("score_pct"))
        if score is not None:
            scored.append((score, name))
    metrics: dict[str, Any] = {"hotspot_count": len(candidates)}
    top = max(scored)[1] if scored else (names[0] if names else "")
    if top:
        metrics["top_op"] = top
        if scored:
            metrics["top_op_score_pct"] = max(scored)[0]
    summary = f"热点 {len(candidates)} 个" + (f"，首要 {top}" if top else "")
    return summary, metrics


def _measured_gains(run_dir: Path, round_no: int | None) -> dict[str, Any]:
    """脊柱侧账本读数（measurements 列，与 agent 的 claims 两列分记）。

    本轮实测读 ``round-N/round-N.json`` 的 ``e2e.gain_vs_baseline_pct``，对
    基线累计读 ``state/verdict-N.json`` 的 ``cumulative_gain_vs_baseline_pct``
    （域判定改版后 ``domain_verdict.json`` 已下线，脊柱侧账本是这两个数的
    唯一产出方）。读不到就空——量不到不冒充。
    """
    metrics: dict[str, Any] = {}
    if round_no is None:
        return metrics
    number = int(round_no)
    round_file = _read_json(run_dir / f"round-{number}" / f"round-{number}.json")
    e2e = round_file.get("e2e") if round_file is not None else None
    e2e = e2e if isinstance(e2e, dict) else {}
    value = _num(e2e.get("gain_vs_baseline_pct"))
    if value is not None:
        metrics["round_delta_pct"] = value
    verdict = _read_json(run_dir / "state" / f"verdict-{number}.json")
    derived = verdict.get("derived_state") if verdict is not None else None
    derived = derived if isinstance(derived, dict) else {}
    value = _num(derived.get("cumulative_gain_vs_baseline_pct"))
    if value is not None:
        metrics["cumulative_vs_session_baseline_pct"] = value
    return metrics


def _observed_of(workspace: Path, proposals: list) -> dict[str, Any]:
    """首选提案的自测读数（``internal_validation.observed``），无则空。

    agent 交卷的绝对数（优化后吞吐中位、TTFT/TPOT）只落在提案的自测段里——
    ``claimed_summary`` 带的是相对声明（增量 pct）与延迟，绝对吞吐在
    ``status_detail`` 散文里，pane 不读散文。提案名两种写法都接：相对
    workspace 的路径（``proposals/x.json``，v1.3 交卷件的写法）与裸文件名。
    """
    for name in proposals:
        candidate = workspace / str(name)

        if not candidate.is_file():
            candidate = workspace / "proposals" / Path(str(name)).name

        proposal = _read_json(candidate) or {}
        internal = proposal.get("internal_validation")
        internal = internal if isinstance(internal, dict) else {}
        observed = internal.get("observed")

        if isinstance(observed, dict) and observed:
            return observed

    return {}


def _summarize_kernel(
    run_dir: Path, round_no: int | None
) -> tuple[str, dict[str, Any]]:
    """出口读数：最近一次 kernel agent 交卷（优化后实测、声明增量、实测增益）。"""
    workspace = _latest_workspace(run_dir / "kernel")
    if workspace is None:
        return "KERNEL agent 尚未交卷（无 kernel_result.json）", {}
    result = _read_json(workspace / "kernel_result.json") or {}
    metrics: dict[str, Any] = {}
    status = str(result.get("status") or "")
    if status:
        metrics["status"] = status
    proposals = result.get("proposals")
    proposals = proposals if isinstance(proposals, list) else []
    metrics["proposals"] = len(proposals)
    claimed = result.get("claimed_summary")
    claimed = claimed if isinstance(claimed, dict) else {}
    delta = _num(claimed.get("claimed_e2e_delta_pct"))
    if delta is not None:
        metrics["claimed_e2e_delta_pct"] = delta
    observed = _observed_of(workspace, proposals)
    measured = _num(observed.get("throughput_qps_pooled_median"))
    if measured is not None:
        metrics["measured_throughput_median"] = measured
    latency = claimed.get("claimed_latency")
    latency = latency if isinstance(latency, dict) else {}
    ttft = _num(observed.get("ttft_ms"))
    if ttft is None:
        ttft = _num(latency.get("ttft_ms"))
    if ttft is not None:
        metrics["measured_ttft_ms"] = ttft
    tpot = _num(observed.get("tpot_ms"))
    if tpot is None:
        tpot = _num(latency.get("tpot_ms"))
    if tpot is not None:
        metrics["measured_tpot_ms"] = tpot
    metrics.update(_measured_gains(run_dir, round_no))
    bits: list[str] = []
    # 失败态保留开头的 agent 判词（watcher 据此收起/标红行）；交卷成功则直接
    # 说数——「agent completed · 提案 N 支」是过程账，不是这行该有的读数
    if status and status not in ("completed", "partial"):
        bits.append(f"agent {status}")
    if measured is not None:
        bits.append(f"吞吐 {measured:.2f} tok/s")
    if delta is not None:
        bits.append(f"吞吐增量 {delta:+.2f}%")
    if "round_delta_pct" in metrics:
        bits.append(f"实测 {metrics['round_delta_pct']:+.2f}%")
    if ttft is not None:
        bits.append(f"TTFT {ttft:.1f} ms")
    if tpot is not None:
        bits.append(f"TPOT {tpot:.1f} ms")
    if measured is None and delta is None and "round_delta_pct" not in metrics:
        bits.append(f"提案 {len(proposals)} 支")
    return " · ".join(bits), metrics


def _median(values: list[float]) -> float | None:
    """一列数的中位；空列无中位。"""
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def _measured_medians(records: list) -> dict[str, float]:
    """逐次测量的 ``performance`` 里取三数的中位（产出速度与两侧延迟）。"""
    buckets: dict[str, list[float]] = {
        "generate_speed": [],
        "time_to_first_token": [],
        "time_per_output_token": [],
    }
    for record in records:
        performance = record.get("performance") if isinstance(record, dict) else None
        if not isinstance(performance, dict):
            continue
        for key, bucket in buckets.items():
            value = _num(performance.get(key))
            if value is not None and value > 0:
                bucket.append(value)
    medians: dict[str, float] = {}
    for key, bucket in buckets.items():
        value = _median(bucket)
        if value is not None:
            medians[key] = value
    return medians


def _hyperparam_observed(workspace: Path) -> dict[str, Any]:
    """超参搜索的终局实测：独立复测的胜者中位，或最佳候选的自测读数。

    绝对数只落在 native 运行目录（路径记在 agent 工作区 state.json 的
    ``optix_run_dir``），交卷件 ``result.json`` 只有申报增量。PD 模式的独立
    复测（``pd_search_summary.json`` 的 verification，两侧同 bench）优先；
    无复测件的形态用 ``best_result.json`` 的 ``performance``。读不到就空——
    量不到不冒充。native 的延迟口径是**秒**（引擎自己的 monitor 同口径），
    换算成毫秒是组装侧的事。
    """
    summary = _read_json(workspace / "trials" / "summary.json") or {}
    winner = summary.get("candidate") or {}
    metrics = winner.get("metrics") or {}
    if metrics.get("throughput_median") is not None:
        performance = {"generate_speed": metrics["throughput_median"]}
        for axis, field in (("ttft", "time_to_first_token"), ("tpot", "time_per_output_token")):
            value = (metrics.get("latency") or {}).get(f"{axis}_median_ms")
            if isinstance(value, (int, float)):
                performance[field] = value / 1000
        return performance

    state = _read_json(workspace / "state.json") or {}
    native = workspace / str(state.get("optix_run_dir") or "")

    summary = _read_json(native / "pd_search_summary.json")
    verification = summary.get("verification") if isinstance(summary, dict) else None
    verification = verification if isinstance(verification, dict) else {}
    if verification.get("status") == "verified":
        sides = verification.get("sides")
        sides = sides if isinstance(sides, dict) else {}
        winner = sides.get("winner")
        winner = winner if isinstance(winner, dict) else {}
        records = winner.get("measurements")
        if isinstance(records, list):
            observed = _measured_medians(records)
            if observed:
                return observed

    best = _read_json(native / "best_result.json")
    performance = best.get("performance") if isinstance(best, dict) else None
    if isinstance(performance, dict) and performance:
        return performance
    return {}


def _summarize_hyperparam(
    run_dir: Path, round_no: int | None
) -> tuple[str, dict[str, Any]]:
    """出口读数：最近一次超参搜索交卷（优化后吞吐、申报增量、TTFT/TPOT）。

    交卷件 ``result.json`` 只有申报增量；优化后的绝对数从 native 运行目录的
    终局件读（:func:`_hyperparam_observed`：独立复测的胜者中位优先、最佳候选
    自测兜底）。延迟在 native 里是秒，这里换算成毫秒——与 kernel 行同一种
    字的量纲。脊柱侧实测键不组（``_measured_gains``）：实测增益由域的步骤账
    在上方带着，这里只报搜索自己的终局读数。
    """
    workspace = _latest_workspace(run_dir / "domains" / "hyperparam")
    if workspace is None:
        return "HYPERPARAM agent 尚未交卷（无 result.json）", {}
    result = _read_json(workspace / "result.json") or {}
    metrics: dict[str, Any] = {}
    status = str(result.get("status") or "")
    if status:
        metrics["status"] = status
    proposals = result.get("proposals")
    proposals = proposals if isinstance(proposals, list) else []
    metrics["proposals"] = len(proposals)
    claimed = result.get("claimed_summary")
    claimed = claimed if isinstance(claimed, dict) else {}
    delta = _num(claimed.get("claimed_e2e_delta_pct"))
    if delta is not None:
        metrics["claimed_e2e_delta_pct"] = delta
    observed = _hyperparam_observed(workspace)
    measured = _num(observed.get("generate_speed"))
    if measured is not None:
        metrics["measured_throughput_median"] = measured
    ttft = _num(observed.get("time_to_first_token"))
    if ttft is not None:
        metrics["measured_ttft_ms"] = ttft * 1000
    tpot = _num(observed.get("time_per_output_token"))
    if tpot is not None:
        metrics["measured_tpot_ms"] = tpot * 1000
    bits: list[str] = []
    # 失败态保留开头的 agent 判词（watcher 据此收起/标红行）；交卷成功直接
    # 说数——「agent completed · 提案 N 支」是过程账，不是这行该有的读数
    if status and status not in ("completed", "partial"):
        bits.append(f"agent {status}")
    if measured is not None:
        bits.append(f"吞吐 {measured:.2f} tok/s")
    if delta is not None:
        bits.append(f"吞吐增量 {delta:+.2f}%")
    if ttft is not None:
        bits.append(f"TTFT {ttft * 1000:.1f} ms")
    if tpot is not None:
        bits.append(f"TPOT {tpot * 1000:.1f} ms")
    if not bits:
        bits.append(f"提案 {len(proposals)} 支")
    return " · ".join(bits), metrics


def _summarize_quant(
    run_dir: Path, round_no: int | None
) -> tuple[str, dict[str, Any]]:
    """出口读数：交卷状态与量化自己的两个精度数（基线 / 最优轮）。

    量化的读数不是吞吐而是精度：``metrics.baseline`` 是 FP 阶段的基线分，
    ``best`` 是已跑到的最优一轮。两个数由 agent 侧 state.json 说（它的观察
    协议，与看板同一份源）；state.json 缺席时退回交卷状态与提案数——行不空着，
    也不编数字。
    """
    metrics: dict[str, Any] = {}
    workspace = _latest_workspace(run_dir / "domains" / "quant")
    if workspace is None:
        return "quant 域尚未交卷（无 result.json）", {}
    result = _read_json(workspace / "result.json") or {}
    status = str(result.get("status") or "")
    if status:
        metrics["status"] = status
    proposals = result.get("proposals")
    proposals = proposals if isinstance(proposals, list) else []
    metrics["proposals"] = len(proposals)

    state = _read_json(workspace / "state.json") or {}
    numbers = state.get("metrics") if isinstance(state.get("metrics"), dict) else {}
    baseline = _num(numbers.get("baseline"))
    best = _num(numbers.get("best"))
    if baseline is not None:
        metrics["quant_baseline_accuracy_pct"] = baseline
    if best is not None:
        metrics["quant_best_accuracy_pct"] = best

    bits: list[str] = []
    # 与 hyperparam 同一纪律：失败态留 agent 判词在前（读者据此标红），
    # 交卷成功直接说数
    if status and status not in ("completed", "partial"):
        bits.append(f"agent {status}")
    if baseline is not None:
        bits.append(f"基线精度 {baseline:.2f}%")
    if best is not None:
        bits.append(f"优化后精度 {best:.2f}%")
    if not bits:
        bits.append(f"提案 {len(proposals)} 支")
    return " · ".join(bits), metrics


def _summarize_close(
    run_dir: Path, round_no: int | None
) -> tuple[str, dict[str, Any]]:
    """出口读数：累计收益与终报在场性（``state/verdict-N.json`` + 终报）。"""
    metrics: dict[str, Any] = {}
    derived: dict[str, Any] = {}
    if round_no is not None:
        verdict = _read_json(
            run_dir / "state" / f"verdict-{int(round_no)}.json"
        )
        if verdict is not None and isinstance(
            verdict.get("derived_state"), dict
        ):
            derived = verdict["derived_state"]
    cumulative = _num(derived.get("cumulative_gain_vs_baseline_pct"))
    if cumulative is not None:
        metrics["cumulative_gain_pct"] = cumulative
    bits: list[str] = []
    if cumulative is not None:
        bits.append(f"累计收益 {cumulative:+.1f}%")
    bits.append(
        "终报已生成" if (run_dir / "final_report.md").is_file() else "终报缺席"
    )
    return " · ".join(bits), metrics


# key（文件 key）→ 出口提取器。signature 统一 ``(run_dir, round_no) ->
# (summary, metrics)``；round_no 是**离开该相位时的机器轮号**（profile 的
# hotspots、close 的 verdict 按轮号定位产物）。
SUMMARIZERS: dict[str, Any] = {
    "initialization": _summarize_initialization,
    "preflight": _summarize_preflight,
    "baseline": _summarize_baseline,
    "profile": _summarize_profile,
    "kernel": _summarize_kernel,
    "quant": _summarize_quant,
    "hyperparam": _summarize_hyperparam,
    "final_bench": lambda run_dir, round_no: _summarize_baseline(
        run_dir, round_no, scope="final_bench"
    ),
    "close": _summarize_close,
}


# ---------------------------------------------------------------- 一行话术


def output_text(kind: str, result: Any, repeat: Any = None) -> str:
    """一个任务的一行人话（``outputs`` 条目的 ``text`` 半边）。

    入：``kind`` 任务类型、``result`` :class:`~tuner.tasks.model.TaskResult`
    （读 status/metrics/error）、``repeat`` 轮次的兜底来源——失败的
    TaskResult 不携带 metrics，轮次从任务参数传入。出：一行文本；
    ``blocked``（资源推迟，不是事实）与空话术返回空串，调用方跳过。失败行
    同样带名字与轮次——「哪一轮失败的」是行自己的事实，不靠读者从上下文数。
    """
    status = str(getattr(result, "status", "") or "")
    if status == "blocked":
        return ""
    metrics = getattr(result, "metrics", None)
    metrics = metrics if isinstance(metrics, dict) else {}

    number = _num(metrics.get("repeat"))
    if number is None:
        number = _num(repeat)
    if kind == "bench.perf":
        name = f"perf 第 {int(number)} 轮" if number is not None else "perf"
    elif kind == "bench.golden":
        name = f"golden 第 {int(number)} 轮" if number is not None else "golden"
    else:
        name = kind

    if status != "succeeded":
        error = str(getattr(result, "error", "") or "")
        first = error.splitlines()[0].strip() if error else ""
        return f"{name} 失败：{first}" if first else f"{name} 失败"

    if kind == "bench.perf":
        parts = [name]
        throughput = _num(metrics.get("throughput"))
        if throughput is not None:
            parts.append(f"{throughput:g} tok/s")
        return " · ".join(parts)
    if kind == "bench.golden":
        # golden 单轮没有成绩（一致率要等比对），能说的是采了多少条——
        # 采样缺了在收尾的比对前就能从行上看出。条数读执行器数的
        # prediction_samples（文件里的行数），不是文件数：一轮全部
        # 预测落在一个文件里，文件数永远是 1。
        parts = [name]
        samples = _num(metrics.get("prediction_samples"))
        if samples is not None:
            parts.append(f"采样 {int(samples)} 条")
        return " · ".join(parts)
    if kind in ("profile.collect", "profile.parse"):
        action = "采集" if kind == "profile.collect" else "解析"
        load = str(metrics.get("load") or "")
        return f"{action} {load}".rstrip()
    if kind == "profile.plan":
        loads = _num(metrics.get("loads"))
        return f"规划 {int(loads)} 个负载" if loads is not None else "画像规划完成"
    if kind == "env.preflight_check":
        # cannbot 自愈事实一行短文案（与 aisbench 的 `检查完成` 同格式）：
        # clone 成功说装了几个，已在位说在位，失败给原因首行——pane 的
        # 步骤行 tail 直接吃这段，不再织长句
        if metrics.get("cannbot_install_error"):
            first = str(metrics["cannbot_install_error"]).splitlines()[0].strip()
            return f"核对完成；cannbot 自愈失败：{first}"
        count = metrics.get("cannbot_skill_count")
        count = int(count) if count is not None else None
        if metrics.get("cannbot_installed_this_run"):
            return f"cannbot skills 下载完成（{count if count is not None else '?'} 个）"
        if metrics.get("cannbot_skills_ok") is True:
            return f"核对完成；cannbot 在位（{count if count is not None else '?'} 个 skill）"
        return "核对完成"
    if kind == "service.start":
        return "vLLM 服务已起"
    if kind == "bench.aggregate":
        return "性能汇总完成"
    if kind == "report.golden_compare":
        # 底座互比（基线侧）完成即亮一致率——floor 是三轮两两互比的最低
        # 一致率，不必等阶段收尾的总结行才知道精度面站稳了没有
        floor = _num(metrics.get("baseline_floor"))
        if floor is not None:
            return f"golden 一致率 {floor:g}%"
        return "golden 比对完成"
    if kind == "report.baseline_summary":
        throughput = _num(metrics.get("throughput_median"))
        return (
            f"基线摘要就绪（吞吐 {throughput:g} tok/s）"
            if throughput is not None
            else "基线摘要就绪"
        )
    return f"{kind} 完成"


# ---------------------------------------------------------------- 累加器


def _fresh_stage(phase: str) -> dict[str, Any]:
    """stages 数组里一个阶段项的初始态（pending、未进过）。"""
    return {
        "id": phase,
        "status": "pending",
        "visit": 0,
        "started_at": None,
        "finished_at": None,
        "reason": None,
        "summary": None,
        "metrics": None,
        "steps": [],
        "outputs": [],
    }


def _stage_of(stages: list[dict[str, Any]], phase: str) -> dict[str, Any] | None:
    """stages 数组里的阶段项（按机器相位名找）；不在目录（BLOCKED 等）None。"""
    for stage in stages:
        if stage.get("id") == phase:
            return stage
    return None


def _fresh_doc() -> dict[str, Any]:
    """stages 顶层数组形态（kernel 同构：清单 + 指针）。九个阶段一次预建，
    就像 kernel agent 拉起时 initialize() 把它的全部 stage 写全。"""
    return {
        "updated_at": _now(),
        "current_stage": "",
        "status": "running",
        "stages": [_fresh_stage(spec["phase"]) for spec in PHASE_CATALOG.values()],
    }


class RunProgress:
    """外层进度账的持有者：stages 顶层数组 + 指针，按 phase 生命周期累积
    并原子落盘到 run 根 state.json 顶层（kernel agent 的 state.json 同构：
    清单 + current_stage/current_step 指针；current_step 归 WorkflowState
    的 _refresh_workflow_state 写，本类只写 stages/current_stage）。

    单写者（协调器进程）+ 原子写（rename 语义）——读方（bridge）不会读到
    半个文件。每个变更后即落盘：崩溃时丢的只是最后一次变更。
    """

    def __init__(
        self, run_dir: Path | str, *, run_id: str = "", model: str = ""
    ) -> None:
        self.run_dir = Path(run_dir)
        self.run_id = run_id
        self.model = model
        self._doc = _fresh_doc()

    # ------------------------------------------------------------ 装载

    @classmethod
    def load(
        cls, run_dir: Path | str, *, run_id: str = "", model: str = ""
    ) -> "RunProgress":
        """出：进度持有者。盘上有顶层 ``stages``（本形态）则装载续写
        （resume）；缺失或坏件则空文档——outputs 丢了就丢了（不可重放），
        summary/metrics 仍会在出口由提取器从产物重写。"""
        self = cls(run_dir, run_id=run_id, model=model)
        host = _read_json(self.run_dir / HOST_FILE)
        if isinstance(host, dict) and isinstance(host.get("stages"), list):
            self._doc = {
                "updated_at": str(host.get("updated_at") or _now()),
                "current_stage": str(host.get("current_stage") or ""),
                "status": str(host.get("status") or "running"),
                "stages": host["stages"],
            }
        return self

    # ------------------------------------------------------------ 生命周期

    def enter(self, phase: str, *, started_at: str | None = None) -> None:
        """phase 入口：阶段项置 running 并写入该阶段的全部步骤清单
        （``steps`` 子数组，进入时一次预建——kernel agent 的 initialize()
        预建 stages 的外层对位物）；重入则重开（见模块说明）。"""
        stage = _stage_of(self._doc["stages"], phase)
        if stage is None:
            return  # BLOCKED 等不在目录里的相位不占步骤位
        key = KEY_OF_PHASE.get(phase, "")
        stage["status"] = "running"
        stage["visit"] = int(stage.get("visit") or 0) + 1
        stage["started_at"] = started_at or _now()
        stage["finished_at"] = None
        stage["reason"] = None
        stage["summary"] = None
        stage["metrics"] = None
        if stage["visit"] > 1:
            # 步骤账本保留（done 是历史事实），被打断的 running 回 pending；
            # outputs 原样保留——agent 相位的重入还靠它续账（checklist 相位
            # 的 outputs 本来就空，两不相扰）
            stage["steps"] = _reset_checklist(stage.get("steps") or [])
        else:
            stage["steps"] = _fresh_checklist(key)
        self._doc["current_stage"] = phase
        self._doc["status"] = "running"
        self._save()

    def expect(self, kind: str, rounds: int, labels: list[str] | None = None) -> None:
        """预置某步骤的轮数与轮次标签（相位入口调用，D4/G-07）。

        轮数未知时 ``finish_step`` 只会收账轮次实例、不会把步骤置 done；相位
        入口先把 ``rounds`` 与 ``rounds_detail`` 落进账本，pane 才能一次显示
        4 轮（预热 + 3 计量）而非「盘上 4 个任务、界面 3 轮」。幂等：已有轮次
        实例只补标签、不重置状态，断点恢复不会抹掉已完成的轮。
        """
        count = int(rounds)
        entry = self._current_entry()
        checklist = entry.get("steps") if entry is not None else None
        if not isinstance(checklist, list) or not checklist or count <= 0:
            return
        item = _step_of(checklist, kind)
        item["rounds"] = count
        detail = item.get("rounds_detail")
        detail = detail if isinstance(detail, list) else []
        # 收缩（终测闭环：先预置 3 轮、首轮闭环后改 1 轮）：只裁未开始的轮，
        # 已 done/failed 的轮保留为审计痕迹，pane 的「轮数」与列表同源
        detail = [round_item for round_item in detail
                  if int(round_item.get("no") or 0) <= count
                  or round_item.get("status") != "pending"]
        by_number = {int(entry_.get("no") or 0): entry_ for entry_ in detail}
        for number in range(1, count + 1):
            round_item = by_number.get(number)
            if round_item is None:
                round_item = {"no": number, "label": None, "status": "pending", "result": None}
                detail.append(round_item)
            if labels and number <= len(labels) and labels[number - 1]:
                round_item["label"] = labels[number - 1]
        detail.sort(key=lambda entry_: int(entry_.get("no") or 0))
        item["rounds_detail"] = detail
        item["rounds_done"] = sum(1 for entry_ in detail if entry_.get("status") == "done")
        if item["rounds_done"] >= count and item.get("status") != "failed":
            item["status"] = "done"
        self._save()

    def begin_step(self, kind: str, round_no: int | None = None) -> None:
        """任务派发即置 ``running``：执行前读者（pane）就知道这一步开始了。

        轮次类步骤（bench 的 ``repeat`` 有号）把对应轮次实例也置 running；
        无号的轮次类取首个 pending 实例。当前
        entry 无 steps 或为空（agent 相位无目录）时 no-op——那边走
        outputs。重试（同号重派）由 ``_bump_attempt`` 记第几次尝试。
        """
        entry = self._current_entry()
        checklist = entry.get("steps") if entry is not None else None
        if not isinstance(checklist, list) or not checklist:
            return
        item = _step_of(checklist, kind)
        _bump_attempt(item)
        item["status"] = "running"
        item["result"] = None
        round_item = _round_of(item, round_no)
        if round_item is not None:
            _bump_attempt(round_item)
            round_item["status"] = "running"
        self._save()

    def update_step(self, kind: str, text: str) -> None:
        entry = self._current_entry()
        for item in (entry or {}).get("steps") or []:
            if item["id"] == kind and item["status"] == "running":
                item["result"] = text
                self._save()
                return

    def finish_step(
        self,
        kind: str,
        status: str,
        text: str,
        metrics: Any = None,
        round_no: int | None = None,
    ) -> None:
        """任务收账：步骤/轮次置 ``done``/``failed``，写 result 与 metrics。

        轮次类步骤：实例收账并累 ``rounds_done``，全轮齐则步骤置 done；
        单发步骤：直接置状态。失败重跑由 begin_step 重置 running，幂等。
        agent 相位（无 steps）不在此收账——走 outputs 事件流。
        """
        entry = self._current_entry()
        checklist = entry.get("steps") if entry is not None else None
        if not isinstance(checklist, list) or not checklist:
            return
        item = _step_of(checklist, kind)
        failed = status == "failed"
        round_item = _round_of(item, round_no, running_first=True)
        if round_item is not None:
            round_item["status"] = "failed" if failed else "done"
            round_item["result"] = text or None
            detail = item.get("rounds_detail") or []
            item["rounds_done"] = sum(
                1 for entry_ in detail if entry_.get("status") == "done"
            )
            rounds = _num(item.get("rounds"))
            if rounds is not None and item["rounds_done"] >= int(rounds):
                item["status"] = "done"
            elif failed:
                item["status"] = "failed"
        else:
            item["status"] = "failed" if failed else "done"
            item["result"] = text or None
        if metrics:
            item["metrics"] = metrics
        self._save()

    def task_result(
        self,
        kind: str,
        status: str,
        text: str,
        metrics: Any = None,
        repeat: Any = None,
    ) -> None:
        """任务结果的统一入口：coordinator 不感知两种账本。

        当前相位有非空 steps（非 agent 相位）改步骤状态；空或缺席
        （agent 相位/旧结构）退回 ``note`` 事件流。"""
        entry = self._current_entry()
        checklist = entry.get("steps") if entry is not None else None
        if isinstance(checklist, list) and checklist:
            number = _num(repeat)
            self.finish_step(
                kind,
                status,
                text,
                metrics=metrics,
                round_no=int(number) if number is not None else None,
            )
            return
        if text:
            self.note(kind, text, data=metrics)

    def note(self, kind: str, text: str, data: Any = None) -> None:
        """执行中的更新：向当前条目 ``outputs`` 追加一条（截到上限）。"""
        if not text:
            return
        entry = self._current_entry()
        if entry is None:
            return
        record: dict[str, Any] = {"at": _now(), "kind": kind, "text": text}
        if data is not None:
            record["data"] = data
        outputs = entry.get("outputs")
        if not isinstance(outputs, list):
            outputs = []
            entry["outputs"] = outputs
        outputs.append(record)
        if len(outputs) > MAX_OUTPUTS:
            del outputs[: len(outputs) - MAX_OUTPUTS]
        self._save()

    def finish(
        self,
        phase: str,
        reason: str,
        *,
        round_no: int | None = None,
        status: str = "done",
    ) -> None:
        """phase 出口：跑提取器写 ``summary``/``metrics`` 并置条目状态。

        ``status``＝``done``（正常走完）或 ``blocked``（该 phase 是被停车
        打断的来源）；``round_no``＝离开该相位时的机器轮号（提取器按它定位
        轮级产物）。
        """
        stage = _stage_of(self._doc["stages"], phase)
        if not isinstance(stage, dict):
            return
        key = KEY_OF_PHASE.get(phase, "")
        summarizer = SUMMARIZERS.get(key)
        summary, metrics = (
            summarizer(self.run_dir, round_no) if summarizer is not None else ("", {})
        )
        stage["status"] = status
        stage["finished_at"] = _now()
        stage["reason"] = reason or None
        stage["summary"] = summary or None
        stage["metrics"] = metrics if metrics else {}
        # 正常走完的 phase：条件未触发而没跑的步骤（无数据集跳过 golden、
        # 单份 golden 不派互比）标 skipped——读者看到的是「没发生」而不是
        # 「卡住了」。blocked 出口不动账本（重入续写，未完的步骤还要跑）。
        if status == "done":
            for item in stage.get("steps") or []:
                if item.get("status") == "pending":
                    item["status"] = "skipped"
        self._save()

    def set_status(self, status: str, *, current_phase: str | None = None) -> None:
        """顶层状态（running/blocked/paused/stopped/budget_exhausted/closed）。"""
        self._doc["status"] = status
        if current_phase is not None:
            key = current_phase if current_phase in PHASE_CATALOG else KEY_OF_PHASE.get(
                current_phase, ""
            )
            self._doc["current_stage"] = PHASE_CATALOG[key]["phase"] if key else ""
        self._save()

    @property
    def current_phase(self) -> str:
        """出：当前阶段的文件 key（小写，如 ``baseline``；空串 = 尚无步骤）。"""
        stage = str(self._doc.get("current_stage") or "")
        return KEY_OF_PHASE.get(stage, "")

    # ------------------------------------------------------------ 内部

    def _current_entry(self) -> dict[str, Any] | None:
        stages: list[dict[str, Any]] = self._doc["stages"]
        stage = _stage_of(stages, str(self._doc.get("current_stage") or ""))
        if stage is None:
            # 指针缺席（尚未 enter 过）：取最后一个 running 的阶段项
            for item in reversed(stages):
                if item.get("status") == "running":
                    stage = item
                    break
        return stage if isinstance(stage, dict) else None

    def _save(self) -> None:
        self._doc["updated_at"] = _now()
        try:
            # 读-改-写快照宿主（读的是最新盘面，同进程串行无覆盖）。进度写方
            # 只碰 stages/current_stage/status/updated_at 四键，WorkflowState
            # 的快照键（contract/phase/current_step/best…）原样保留。宿主读不
            # 出 dict（未建/坏件）则以进度四键开新档。
            host = _read_json(self.run_dir / HOST_FILE)
            if not isinstance(host, dict):
                host = {}
            host["stages"] = self._doc["stages"]
            host["current_stage"] = self._doc["current_stage"]
            host["status"] = self._doc["status"]
            host["updated_at"] = self._doc["updated_at"]
            atomic_write_json(self.run_dir / HOST_FILE, host)
        except OSError:
            # 落盘失败不中断循环（与 _write_phase_snapshot 同纪律）：进度是
            # 展示面，不是判定输入。
            pass


# ---------------------------------------------------------------- 内部


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _num(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _workspace_key(name: str) -> tuple[int, int]:
    """``c{M}-r{N}`` 工作区名的排序键；不匹配命名约定排最前（最旧）。"""
    match = re.match(r"^c(\d+)-r(\d+)$", name)
    if match is None:
        return (-1, -1)
    return (int(match.group(1)), int(match.group(2)))


def _latest_workspace(root: Path) -> Path | None:
    """``<root>/c{M}-r{N}`` 里最新一份**带交卷件**的工作区。

    交卷件两种名：kernel 树是 ``kernel_result.json``（kernel 槽边界面），域树
    是 ``result.json``（v1.3 域回账件——``domain_verdict.json`` 已下线）。
    """
    if not root.is_dir():
        return None
    best: Path | None = None
    for entry in sorted(root.iterdir(), key=lambda path: path.name):
        if not entry.is_dir():
            continue
        if not (
            (entry / "kernel_result.json").is_file()
            or (entry / "result.json").is_file()
        ):
            continue
        if best is None or _workspace_key(entry.name) > _workspace_key(best.name):
            best = entry
    return best


def _latest_round_file(run_dir: Path, filename: str) -> Path | None:
    """``round-N/<filename>`` 里轮号最大的一份；无则 None。"""
    best: Path | None = None
    best_no = -1
    for entry in run_dir.glob("round-*"):
        if not entry.is_dir() or not (entry / filename).is_file():
            continue
        try:
            number = int(entry.name.removeprefix("round-"))
        except ValueError:
            continue
        if number > best_no:
            best_no = number
            best = entry / filename
    return best


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
