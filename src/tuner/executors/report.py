"""汇总产物的执行器（E2E_VALIDATE 与 CLOSE 阶段）。

三个动作：

- ``report.golden_compare`` 调用 ``compare_aisbench_predictions.py`` 比对基线与
  优化后的逐请求预测，给出精度是否通过。
- ``report.round_summary`` 组装 ``round-N/round-N.json``。该文件是判定阶段的唯一
  输入，字段须严格符合约定，故组装后即按同一套校验规则自检，不合格直接判失败，
  不等到判定阶段才暴露。
- ``report.projection`` 调用 ``e2e_projection_report.py`` 生成算子收益到整网收益的
  折算报告。

终报 ``final_report.md`` 不在其中：它不是任务而是收口的一部分，由协调器在进入
CLOSE 的当刻经 :func:`write_final_report` 内联确定性生成（零 LLM 零提案）。

收益口径有两个且都必须给出：相对基线反映累计效果，相对上次保留态反映本轮增量。
判定按后者决定保留还是回退——只看累计收益会把"本轮变差但仍高于基线"误判为有效。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from tuner import measurement
from tuner.domains.result import proposal_refs
from tuner.executors.base import (
    ERROR_CONTRACT,
    ERROR_SCRIPT,
    ExecutorDeps,
    artifact,
    failed,
    succeeded,
)
from tuner.state import codeid, schema
from tuner.state.bench_lock import CALIBER_KEYS, build_bench_lock
from tuner.tasks.model import RunnerContext, TaskResult

__all__ = [
    "accuracy_aggregate",
    "baseline_summary",
    "golden_compare",
    "perf_aggregate",
    "projection",
    "register",
    "round_summary",
    "write_final_report",
]

E2E_SKILL = "aisbench-model-benchmark"
REPORT_SKILL = "tuning-evidence-report"

# 口径锁（BENCH_LOCK_KEYS / CALIBER_KEYS / build_bench_lock）已搬至
# state/bench_lock.py——谓词层（冻结输入）与执行器层共用同一把锁的构造，
# 此处经 import 保持本模块命名空间可见（契约测试按 report.build_bench_lock
# 取用），行为不变。


def _warning_lines(document: dict[str, Any]) -> list[str]:
    """Old summaries may have a scalar warning or an explicit null."""
    value = document.get("warnings")
    if value is None:
        return []
    return [str(item) for item in value] if isinstance(value, list) else [str(value)]


def baseline_summary(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """组装基线摘要。

    以吞吐和 GPQA 实测统计为准。协议、服务会话和统计口径等辅助信息
    不完整时保留原始读数，并将可比性风险写入摘要。
    """
    params: dict[str, Any] = context.task.params
    scope = str(params.get("scope") or "baseline")
    baseline_dir = deps.run_dir / scope

    perf = _read_json_dict(baseline_dir / "e2e" / "perf_summary.json") or {}
    throughput = perf.get("throughput_median")
    if not measurement._is_number(throughput):
        return failed(
            f"缺少基线性能汇总：{scope}/e2e/perf_summary.json"
            "——先跑满基线 perf 轮并汇总，再重提本任务",
            ERROR_CONTRACT,
        )
    warnings = _warning_lines(perf)
    resolved = params.get("resolved")
    if not isinstance(resolved, dict) or not resolved:
        if resolved is not None:
            warnings.append("已解析配置为空或格式异常，尝试读取 baseline/resolved.json")
        resolved = _load_resolved(deps)
    bench_lock = build_bench_lock(resolved or {})
    absent = [key for key in CALIBER_KEYS if key not in bench_lock]
    if absent:
        warnings.append(f"度量口径缺少 {'、'.join(absent)}，未确认可比性")

    payload = {
        "throughput_median": throughput,
        "bench_lock": bench_lock,
        "metric": "output_throughput",
        # 延迟 SLO 已收归 hyperparam 的 e2e_config.optix 段，不再随基线摘要落盘：
        # baseline.json 不是 run 级延迟声明面，kernel/quant 也不读它。
        # 多指标聚合面（刀② (f)）：TTFT/TPOT/ITL 中位（跨轮取中位）随基线摘要
        # 落档——后续轮次与终报的延迟面参照；稳健带一并带出（判读注记的口径面）。
        # 三注记位常驻键、无事写 null（离群轮处置 / 布局口径桥 / 延迟锚降级理由）
        # ——「没量到」与「无话要说」都是 null，但键在场＝终报可按「无注记」占位。
        # 汇总无此键（旧代码产物）时同样写 null：位常在，值可缺。
        "latency": perf.get("latency"),
        "noise_band_pct": perf.get("noise_band_pct"),
        "perf_outlier_note": perf.get("perf_outlier_note"),
        "json_layout_bridge": perf.get("json_layout_bridge"),
        "ttft_gate_note": perf.get("ttft_gate_note"),
        # 基线测于何时（④ 基线新鲜度）。取基线环境快照的 captured_at——那是
        # 与这组吞吐数字同一场测量的时间，比文件 mtime 可靠（mv/cp 会改 mtime）。
        # 快照缺失（老 run / 未采）时为 None：年龄门读到 None 按"量不到"放行，
        # 不拿猜的时间拦人
        "measured_at": _env_captured_at(baseline_dir),
    }

    from tuner.executors.aisbench_baseline import PROTOCOL

    gpqa = _read_json_dict(baseline_dir / "e2e/accuracy/gpqa.json")
    if not gpqa or not measurement._is_number(gpqa.get("accuracy_pct")):
        return failed("缺少 GPQA 精度统计，请核对精度测量和汇总结果", ERROR_CONTRACT)
    for label, stats in (("性能", perf), ("GPQA", gpqa)):
        if stats.get("baseline_protocol") != PROTOCOL:
            warnings.append(f"{label} baseline_protocol 缺失或不一致，保留实测统计")
    perf_session, gpqa_session = perf.get("service_session"), gpqa.get("service_session")
    if (not all(isinstance(s, dict) and s.get("id") for s in (perf_session, gpqa_session))
            or not _baseline_sessions_compatible(perf_session, gpqa_session)):
        warnings.append("性能和 GPQA 服务会话缺失或不一致，无法确认来自同一原始服务")
    stage = perf.get("metric_stage")
    if stage not in ("stable", "total"):
        warnings.append(f"性能统计口径 metric_stage 缺失或异常（{stage!r}），未确认可比性")
    payload.update(baseline_protocol=PROTOCOL, metric_stage=stage,
                   gpqa=gpqa, perf_evidence_refs=perf.get("evidence_refs", []),
                   comparison_threshold_pct=2.0,
                   # 3×3 口径的增量字段（全可选：老 run 缺键时写 None，读侧不报错）
                   noise_band_limit_pct=perf.get("noise_band_limit_pct"),
                   noise_band_generation=perf.get("noise_band_generation"),
                   perf_rounds=perf.get("rounds"),
                   perf_warmup_rounds=measurement.DEFAULT_WARMUP_ROUNDS,
                   accuracy_rounds=gpqa.get("rounds"),
                   accuracy_rounds_used=gpqa.get("accuracy_rounds_used"),
                   accuracy_rounds_total=gpqa.get("accuracy_rounds_total"),
                   accuracy_round_values=gpqa.get("round_values"),
                   accuracy_dropped_rounds=gpqa.get("dropped_rounds"),
                   accuracy_outlier_rule=gpqa.get("outlier_rule"),
                   # 绝对百分点（pp），与历史 comparison_threshold_pct（相对百分比）
                   # 单位不同名近，刻意拆成两个键（G-12）
                   accuracy_drift_threshold_pp=measurement.plan_number(
                       params, "accuracy_drift_threshold_pp", measurement.DEFAULT_ACCURACY_DRIFT_PP))
    warnings.extend(_warning_lines(gpqa))
    if scope == measurement.FINAL:
        # 终测读数与基线的差值只作记录。
        reference_baseline = _read_json_dict(deps.run_dir / "baseline" / "baseline.json") or {}
        reference = reference_baseline.get("throughput_median")
        if isinstance(reference, (int, float)) and not isinstance(reference, bool) and reference:
            payload["throughput_delta_pct"] = round(100 * (throughput / reference - 1), 2)
        payload["accuracy_drift_pp"] = gpqa.get("accuracy_drift_pp")
        payload["accuracy_within_threshold"] = gpqa.get("accuracy_within_threshold")
    rel = f"{scope}/baseline.json"
    errors = schema.validate_baseline(payload, path=rel)
    warnings.extend(str(e) for e in errors)
    if warnings:
        payload["warnings"] = warnings
        logging.getLogger(__name__).warning("%s 汇总告警：%s", scope, warnings)

    output_path = baseline_dir / "baseline.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return succeeded(
        artifacts=[artifact(rel, "baseline_summary")],
        metrics={
            "throughput_median": throughput,
            "bench_lock_keys": sorted(bench_lock),
            "warnings": warnings,
        },
        evidence=[{"path": rel, "fields": ["throughput_median", "bench_lock"]}],
    )


def _round_error(rounds) -> str | None:
    """出：坏轮件的一句话清单（路径 + 原因）；无坏件时为 None。"""
    if not rounds.skipped:
        return None
    return "；".join(f"{item.path}（{item.reason}）" for item in rounds.skipped)


def _perf_outlier_note(stats) -> str | None:
    """出：离群轮与预热弃轮的处置注记（无事为 None，终报按无注记占位）。"""
    parts: list[str] = []
    if stats.warmup_dropped:
        parts.append(f"预热轮 r{stats.warmup_dropped['round']} 已弃"
                     f"（吞吐={stats.warmup_dropped['throughput']:g}，不计入统计）")
    if stats.outlier_rounds:
        detail = "、".join(f"r{item['round']}={item['throughput']:g}" for item in stats.outlier_rounds)
        parts.append(f"离群轮只注记不剔除：{detail}（1.5×IQR 栅外）")
    return "；".join(parts) or None


def perf_aggregate(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """性能统计：读本范围的性能轮件，写 ``e2e/perf_summary.json``（唯一写方）。

    入统计的是计量轮（当前无独立预热轮）；中位数、``band=max(IQR%,MAD%)``、1.5×IQR 栅外
    只注记。基线噪声带超限时保存实测结果并返回失败，终测仅告警。
    """
    params: dict[str, Any] = context.task.params
    scope = str(params.get("scope") or measurement.BASELINE)
    from tuner.executors.aisbench_baseline import PROTOCOL

    rounds = measurement.read_rounds(deps.run_dir, scope, measurement.PERF, protocol=PROTOCOL)
    back = _round_error(rounds)
    limit_pct = measurement.plan_number(params, "noise_band_limit_pct", measurement.DEFAULT_NOISE_BAND_LIMIT_PCT)
    try:
        stats = measurement.perf_stats(
            rounds,
            warmup_rounds=measurement.plan_number(params, "perf_warmup_rounds", measurement.DEFAULT_WARMUP_ROUNDS),
            perf_rounds=measurement.plan_number(params, "perf_rounds", measurement.DEFAULT_PERF_ROUNDS),
            limit_pct=limit_pct,
        )
    except measurement.MeasurementError as exc:
        if back:
            return failed(f"{scope} 性能汇总未通过：{exc}；轮件异常：{back}——请核对该轮后重提",
                          ERROR_CONTRACT, metrics={"human_required": "perf_round_rejected"})
        return failed(f"{scope} 性能汇总未通过：{exc}——按报错核对轮件后重跑本汇总",
                      ERROR_CONTRACT,
                      metrics={"human_required": "perf_aggregate_rejected"})

    loads: list[float] = []
    for record in rounds:
        load = record.data.get("host_load")
        if record.role == measurement.MEASURED and isinstance(load, dict):
            value = load.get("loadavg_1m")
            if measurement._is_number(value):
                loads.append(float(value))
    payload = {
        "throughput_median": stats.throughput_median,
        "throughput_rounds": stats.throughput_rounds,
        "rounds": stats.rounds,
        "spread_pct": stats.spread_pct,
        "metric": "output_throughput",
        "noise_band_pct": stats.noise_band_pct,
        "iqr_pct": stats.iqr_pct,
        "mad_pct": stats.mad_pct,
        # 代际字段：下游据此决定读旧口径（无带）还是实测带（§12）
        "noise_band_generation": "measured",
        "noise_band_limit_pct": stats.noise_band_limit_pct,
        "baseline_valid": stats.baseline_valid,
        "warmup_dropped": stats.warmup_dropped,
        "outlier_rounds": stats.outlier_rounds,
        "perf_outlier_note": _perf_outlier_note(stats),
        # 轮件布局在本版只有一种形态，桥字段常驻写 null（终报按无注记占位）
        "json_layout_bridge": None,
        "ttft_gate_note": None,
        "latency": stats.latency,
        # 会话面由 service_session.id 单值表达：统计入口已强制各计量轮同会话
        # （不一致即失败），因此基线不产出集合面，也不写 restart_detected——
        # 那两个键是候选轮聚合件的口径，这里没有读者。
        "host_loadavg_rounds": loads or None,
        "metric_stage": stats.metric_stage,
        "baseline_protocol": PROTOCOL,
        "service_session": {"id": stats.service_session},
        "evidence_refs": stats.evidence_refs,
        "sources": stats.sources,
    }
    warnings = [w for record in rounds for w in _warning_lines(record.data)]
    if back:
        warnings.append(f"性能计量轮次已齐，忽略多余的异常轮件：{back}")
        logging.getLogger(__name__).warning("%s", warnings[-1])
    if not stats.baseline_valid:
        warnings.append(f"噪声带 {stats.noise_band_pct}% 超过阈值 {limit_pct}%，实测结果仅供参考")
    if warnings:
        payload["warnings"] = warnings
    if scope == measurement.FINAL:
        measured = [record for record in rounds if record.role == measurement.MEASURED]
        concurrencies = [record.data.get("concurrency") for record in measured
                         if type(record.data.get("concurrency")) is int]
        if concurrencies:
            baseline_spec = _read_json_dict(deps.run_dir / "bench_spec.json") or {}
            baseline_perf = baseline_spec.get("perf")
            baseline_concurrency = (baseline_perf.get("concurrency")
                                    if isinstance(baseline_perf, dict) else None)
            payload.update(concurrency=concurrencies[0],
                           baseline_concurrency=baseline_concurrency,
                           same_concurrency_as_baseline=concurrencies[0] == baseline_concurrency)
        recommendations = [record.data.get("workload_recommendation") for record in rounds
                           if isinstance(record.data.get("workload_recommendation"), str)]
        if recommendations:
            payload["workload_recommendation"] = recommendations[0]
    path = measurement.paths(deps.run_dir, scope, measurement.PERF)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    rel = path.relative_to(deps.run_dir).as_posix()
    if scope == measurement.BASELINE and not stats.baseline_valid:
        return failed(
            f"基线吞吐噪声带 {stats.noise_band_pct:g}% 超过阈值 {limit_pct:g}%，"
            f"各轮吞吐 {stats.throughput_rounds}。请核对设备负载并重测基线，直接续跑会复用已有轮次",
            ERROR_CONTRACT,
            metrics={"human_required": "perf_aggregate_rejected", "noise_band_pct": stats.noise_band_pct,
                     "noise_band_limit_pct": limit_pct, "warnings": warnings},
        )
    return succeeded(
        metrics={
            "throughput_median": stats.throughput_median,
            "rounds": stats.rounds,
            "noise_band_pct": stats.noise_band_pct,
            "noise_band_limit_pct": stats.noise_band_limit_pct,
            "warnings": warnings,
        },
        artifacts=[artifact(rel, "perf_summary")],
        evidence=[{"path": rel,
                   "fields": ["throughput_median", "throughput_rounds", "noise_band_pct",
                              "baseline_valid"]}],
    )


def accuracy_aggregate(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """精度统计：读本范围的精度轮件，写 ``e2e/accuracy/gpqa.json``（唯一写方）。

    基线（``trim=True``）只接受 3 轮并按规则剔除至多 1 轮取均值；终测
    （``trim=False``）接受 1 或 3 轮、不剔除；终测另算与基线的绝对百分点差值
    与是否闭环（超门限只记录，不拦截）。
    """
    params: dict[str, Any] = context.task.params
    scope = str(params.get("scope") or measurement.BASELINE)
    from tuner.executors.aisbench_baseline import PROTOCOL

    rounds = measurement.read_rounds(deps.run_dir, scope, measurement.ACCURACY, protocol=PROTOCOL)
    back = _round_error(rounds)
    trim = bool(params.get("trim", scope == measurement.BASELINE))
    try:
        stats = measurement.accuracy_stats(
            rounds,
            trim=trim,
            outlier_pct=measurement.plan_number(params, "accuracy_outlier_pct", measurement.DEFAULT_ACCURACY_OUTLIER_PCT),
            spread_ratio=measurement.plan_number(params, "accuracy_outlier_spread_ratio",
                                                 measurement.DEFAULT_ACCURACY_OUTLIER_SPREAD_RATIO),
        )
    except measurement.MeasurementError as exc:
        if back:
            return failed(f"{scope} 精度汇总未通过：{exc}；轮件异常：{back}——请核对该轮后重提",
                          ERROR_CONTRACT, metrics={"human_required": "accuracy_round_rejected"})
        return failed(f"{scope} 精度汇总未通过：{exc}——按报错核对轮件后重跑本汇总",
                      ERROR_CONTRACT,
                      metrics={"human_required": "accuracy_aggregate_rejected"})

    session: dict[str, Any] = {"id": stats.service_session}
    if stats.relaunched:
        session["relaunched"] = True
    payload: dict[str, Any] = {
        "dataset": stats.dataset,
        "accuracy_pct": stats.accuracy_pct,
        "num_samples": stats.num_samples,
        "max_out_len": stats.max_out_len,
        "rounds": stats.rounds,
        "round_values": stats.round_values,
        "spread_pct": stats.spread_pct,
        "dropped_rounds": stats.dropped_rounds,
        "outlier_rule": stats.outlier_rule,
        # 均值实际用了几轮（剔除后），与总轮数分开——展示面不能把 3 轮说成用了 3 轮
        "accuracy_rounds_used": stats.rounds - len(stats.dropped_rounds),
        "accuracy_rounds_total": stats.rounds,
        "service_session": session,
        "baseline_protocol": PROTOCOL,
        "truncation_ratio": stats.truncation_ratio,
        "truncation_warning": stats.truncation_warning,
        "evidence_refs": stats.evidence_refs,
        "sources": stats.sources,
    }
    warnings = [w for record in rounds for w in _warning_lines(record.data)]
    if back:
        warnings.append(f"精度计量轮次已齐，忽略多余的异常轮件：{back}")
    if stats.max_out_len is None:
        warnings.append("精度轮次的 max_out_len 不一致，统计结果仅供参考")
    if scope == measurement.FINAL:
        baseline = _read_json_dict(deps.run_dir / "baseline" / "baseline.json") or {}
        gpqa = baseline.get("gpqa")
        reference = gpqa.get("accuracy_pct") if isinstance(gpqa, dict) else None
        if not measurement._is_number(reference):
            warnings.append("baseline/baseline.json 缺 GPQA 参照，保留终测精度，不计算差值")
        else:
            threshold = measurement.plan_number(params, "accuracy_drift_threshold_pp",
                                                measurement.DEFAULT_ACCURACY_DRIFT_PP)
            result = measurement.drift(stats.accuracy_pct, float(reference), threshold_pp=threshold)
            payload.update(accuracy_drift_pp=result.delta_pp,
                           accuracy_within_threshold=result.within_threshold,
                           accuracy_drift_threshold_pp=threshold)
    if warnings:
        payload["warnings"] = warnings
        logging.getLogger(__name__).warning("%s 精度汇总告警：%s", scope, warnings)
    path = measurement.paths(deps.run_dir, scope, measurement.ACCURACY)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    rel = path.relative_to(deps.run_dir).as_posix()
    # pane 词表用 ``gpqa_accuracy_pct``（与基线摘要同词，避免跨域歧义）；
    # 产物字段仍是 ``accuracy_pct``（数据契约，老口径沿用）。
    return succeeded(
        metrics={"gpqa_accuracy_pct": stats.accuracy_pct, "rounds": stats.rounds,
                 "warnings": warnings, "dropped_rounds": len(stats.dropped_rounds)},
        artifacts=[artifact(rel, "accuracy_summary")],
        evidence=[{"path": rel,
                   "fields": ["accuracy_pct", "round_values", "dropped_rounds"]}],
    )


def golden_compare(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """比对基线与优化后的预测结果。

    入：``context.task.params`` 需含 ``baseline``（基线预测文件列表或清单路径，
    多份时判读端自动进底座法：两两互比建底座、optimized 对全集中位数）与
    ``optimized``（优化后预测，缺省时只建基线底座）；支持 ``round_no`` 与
    ``scope``（``baseline`` 或 ``round-N``，缺省按轮号推）。
    出：成功时产物轮侧为 ``round-N/e2e/accuracy/golden_compare.json``；基线侧
    （scope=baseline，仅建底座）为 ``baseline/e2e/accuracy/golden_base_compare.json``
    ——与 skill 线底座件同名同位，不挤占轮侧判定语义。指标含是否通过与不一致
    条数；底座法时另含 ``baseline_floor``（逐对最低一致率，百分比口径；基线
    摘要的 golden_baseline_consistency 经 /100 边界换算取此值）。精度不通过
    **不判任务失败**——这是有效的业务结论，须落盘供判定阶段读取；任务失败仅指
    比对本身没跑成。
    """
    params: dict[str, Any] = context.task.params
    round_no = int(params.get("round_no", context.task.round_no))
    scope = str(params.get("scope") or f"round-{round_no}")
    baselines = _prediction_files(params.get("baseline"))
    if not baselines:
        return failed(
            "缺少基线预测文件"
            "——先跑 golden 生成基线预测，再带上 baseline 清单重提",
            ERROR_CONTRACT,
        )

    accuracy_dir = deps.run_dir / scope / "e2e" / "accuracy"
    filename = (
        "golden_base_compare.json" if scope == "baseline" else "golden_compare.json"
    )
    output_path = accuracy_dir / filename
    output_path.parent.mkdir(parents=True, exist_ok=True)

    args: list[str] = []
    for item in baselines:
        args += ["--baseline", str(item)]
    optimized = params.get("optimized")
    if optimized:
        for item in _prediction_files(optimized):
            args += ["--optimized", str(item)]
    args += ["--output", str(output_path)]

    result = deps.scripts.run(
        E2E_SKILL,
        "compare_aisbench_predictions.py",
        args,
        output_path=output_path,
        timeout_sec=params.get("timeout_sec", 600),
        log_path=accuracy_dir / "compare.log",
    )
    compared = result.output
    if not isinstance(compared, dict):
        return failed(f"精度比对未产出结果：{result.error_summary()}", ERROR_SCRIPT)

    rel = output_path.relative_to(deps.run_dir).as_posix()
    # 只读脚本实产键（115修 C）：此前首选的 ``pass`` 键从无产出方，单配对模式
    # 脚本又不写 ``passed``——一律折叠成 False，一轮字面全对也被记成精度回归
    # （115 E2E 停泊链的一环）。缺 ``passed``＝灰带判不了，按缺省 False 走保守侧。
    # 判定语义只在轮侧存在：基线侧是「仅建底座」（无 optimized），判读端不写
    # passed——照旧折叠会把「没判」记成「判负」，DB 直读取证面会被带偏
    metrics: dict[str, Any] = {"mismatch_count": compared.get("mismatch_count")}
    if scope != "baseline":
        metrics["precision_pass"] = bool(compared.get("passed", False))
    # 底座下沿（关联项 3）：判读端 optimized 模式直写 ``baseline_floor``；基线侧
    # 「仅建底座」分支只落 ``baseline_pairwise``——下沿＝逐对一致率的最低值，
    # 由执行器就地聚合（判读端零改动红线下，聚合面在本侧）。单配对模式脚本
    # 也不写该键，指标面保持缺省不落（取数方按「量不到」走退化值，不拿 None
    # 冒充实测）。
    floor = compared.get("baseline_floor")
    if floor is None:
        pairwise = compared.get("baseline_pairwise")
        if isinstance(pairwise, list):
            rates = [
                item["match_rate"]
                for item in pairwise
                if isinstance(item, dict)
                and isinstance(item.get("match_rate"), (int, float))
                and not isinstance(item.get("match_rate"), bool)
            ]
            if rates:
                floor = min(float(rate) for rate in rates)
    if floor is not None:
        metrics["baseline_floor"] = floor
    return succeeded(
        artifacts=[artifact(rel, "golden_compare")],
        metrics=metrics,
        evidence=[
            {
                "path": rel,
                "fields": ["passed", "match_rate", "mismatch_count", "baseline_floor"],
            }
        ],
    )


def round_summary(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """组装本轮的判定输入文件。

    入：``context.task.params`` 需含 ``round_no``、``candidates_remaining``（剩余
    候选数）；支持 ``status``（轮状态，默认 ``active``）、``precision_pass``、
    ``service_stable``、``comparable``、``baseline_throughput``、
    ``last_effective_throughput``（缺省时分别取基线汇总与上一轮的保留态吞吐）。
    出：成功时产物为 ``round-N/round-N.json``，指标含本轮吞吐与两个收益口径；
    字段校验不通过时判失败并列出问题字段。

    ``action`` 固定写入 null：本轮尚未裁决，裁决由判定阶段写回。剩余候选数必填，
    漏填会使"候选耗尽"的停止条件永不触发，循环空转至轮数上限。

    量具面两键（刀② (c)/(d)）从两侧 perf 汇总读入 ``e2e``：``noise_band_pct``
    （两侧稳健带宽者——判定面 keep 门「gain > 带才 ACCEPT」）与
    ``comparison_basis``（同服同窗/跨窗——会话方差是否已扣的解读 caveat）。
    两侧汇总量不出时两键缺席：判定面按旧口径走，不硬造。
    """
    params: dict[str, Any] = context.task.params
    round_no = int(params.get("round_no", context.task.round_no))
    round_dir = deps.run_dir / f"round-{round_no}"

    current = _throughput_median(round_dir / "e2e" / "perf_summary.json")
    if current is None:
        return failed(
            f"缺少本轮性能汇总：{round_dir.name}/e2e/perf_summary.json"
            "——先跑满本轮 perf 轮并汇总，再重提本任务",
            ERROR_CONTRACT,
        )

    baseline = params.get("baseline_throughput")
    if baseline is None:
        baseline = _throughput_median(
            deps.run_dir / "baseline" / "e2e" / "perf_summary.json"
        )
    if baseline is None:
        return failed(
            "缺少基线吞吐，无法计算相对基线收益"
            "——先跑基线 perf 汇总，或提案里带上 baseline_throughput 后重提",
            ERROR_CONTRACT,
        )

    last_effective = params.get("last_effective_throughput")
    if last_effective is None:
        last_effective = _last_effective_throughput(deps.run_dir, round_no) or baseline

    if "candidates_remaining" not in params:
        return failed(
            "缺少 candidates_remaining——漏填会使候选耗尽的停止条件永不触发；"
            "派发参数里带上 candidates_remaining 后重提",
            ERROR_CONTRACT,
        )

    payload = {
        "round": round_no,
        "status": params.get("status", "active"),
        "action": None,
        "candidates_remaining": params["candidates_remaining"],
        # 【第六刀产出面】写这份轮摘要的代码身份。消费面（decision.collect）拿
        # 它与当前进程身份比对，失配轮不被新判定代码消费——判据在新代码里跑、
        # 读数在旧代码语义下产出，路由结论两边都不认。codeid.compute 进程内只算
        # 一次，这里的身份是**写侧 import 时刻的那份**，不是本 tick 磁盘上的
        # 那份（见 codeid 模块说明）。task_id 一并落：查"这份摘要是哪次任务写的"
        # 不用再翻任务库
        "producer": {
            "code_id": codeid.compute()["code_id"],
            "task_id": context.task.task_id,
        },
        # 本轮实际使用的度量口径。EV-1 拿它与基线的锁定值逐字段比对——不写则
        # 比对方取不到值，口径一致性判定必然失败。此前 round-N.json 没有这一段，
        # 意味着 E2E_VALIDATE 一旦走到就会判不可比（真机尚未走到该阶段故未暴露）。
        "bench_lock": build_bench_lock(
            params.get("resolved") or _load_resolved(deps) or {}
        ),
        "e2e": {
            "throughput_median": current,
            "gain_vs_baseline_pct": _gain_pct(current, float(baseline)),
            "gain_vs_last_effective_pct": _gain_pct(current, float(last_effective)),
            "precision_pass": bool(params.get("precision_pass", False)),
            "service_stable": bool(params.get("service_stable", False)),
            "comparable": bool(params.get("comparable", True)),
        },
    }
    # 量具面（刀② (c)/(d)）——都从两侧 perf 汇总读事实，不从参数取（判定字段须有
    # 产出方）。缺席＝旧代码产物，按「量不到」走旧口径，不硬造：
    # - noise_band_pct：两侧稳健带的宽者，(d) 的 keep 门（gain > 带才 ACCEPT）；
    # - comparison_basis：两侧服务会话戳比对——same_serving_session＝同服同窗
    #   （会话态方差天然扣除，读数可直接比）；cross_session＝各自成窗（解读须带
    #   caveat，判定面记进 derived_state）。
    baseline_perf = (
        _read_json_dict(deps.run_dir / "baseline" / "e2e" / "perf_summary.json") or {}
    )
    round_perf = _read_json_dict(round_dir / "e2e" / "perf_summary.json") or {}
    noise_band = _combined_noise_band(baseline_perf, round_perf)
    comparison_basis = _comparison_basis(baseline_perf, round_perf)
    if noise_band is not None:
        payload["e2e"]["noise_band_pct"] = noise_band
    if comparison_basis is not None:
        payload["e2e"]["comparison_basis"] = comparison_basis
    # 不可比的原因与"未比较的项"随产物保留。原因决定处置方式（参数不符要改回去重测、
    # 环境漂移要等现场恢复），而 `comparable=false` 本身给不出这个区分。
    # unknown 单列是为了让"没真查"可见——缺快照时不判不可比，但不能让"可比"看起来
    # 像是校验过的结论。
    reasons = params.get("comparable_reasons")
    if reasons:
        payload["e2e"]["comparable_reasons"] = [str(item) for item in reasons]
    unknown = params.get("comparable_unknown")
    if unknown:
        payload["e2e"]["comparable_unknown"] = [str(item) for item in unknown]

    rel = f"round-{round_no}/round-{round_no}.json"
    errors, warnings = schema.validate_round(payload, path=rel, round_no=round_no)
    if errors:
        warnings = [*warnings, *(str(error) for error in errors)]

    output_path = round_dir / f"round-{round_no}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    return succeeded(
        artifacts=[artifact(rel, "round_summary")],
        metrics={
            "throughput_median": current,
            "gain_vs_baseline_pct": payload["e2e"]["gain_vs_baseline_pct"],
            "gain_vs_last_effective_pct": payload["e2e"]["gain_vs_last_effective_pct"],
            "noise_band_pct": noise_band,
            "comparison_basis": comparison_basis,
            "warnings": warnings,
        },
        evidence=[{"path": rel, "fields": ["e2e"]}],
    )


def projection(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """生成算子收益到整网收益的折算报告。

    入：``context.task.params`` 需含 ``op``（算子名）、``operator_baseline`` 与
    ``operator_optimized``（算子级结果）、``e2e_perf_baseline`` 与
    ``e2e_perf_optimized``（整网性能结果）；支持 ``unit_accuracy``、
    ``e2e_accuracy``、``ttft_limit_ms``、``noise_band_pct``、``round_no``、
    ``op_mfu_baseline`` 与 ``op_mfu_optimized``（算子级 MFU 聚合件，缺口 C——
    在场才喂，脚本按自身缺行降级）。
    出：成功时产物为 ``round-N/projection_report.md``——该文件存在是进入判定阶段的
    门禁条件之一。
    """
    params: dict[str, Any] = context.task.params
    round_no = int(params.get("round_no", context.task.round_no))
    required = (
        "op",
        "operator_baseline",
        "operator_optimized",
        "e2e_perf_baseline",
        "e2e_perf_optimized",
    )
    missing = [key for key in required if not params.get(key)]
    if missing:
        return failed(
            f"缺少必需参数：{'、'.join(missing)}——提案里补上所缺参数后重提",
            ERROR_CONTRACT,
        )

    output_path = deps.run_dir / f"round-{round_no}" / "projection_report.md"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    args = [
        "--op",
        str(params["op"]),
        "--operator-baseline",
        str(params["operator_baseline"]),
        "--operator-optimized",
        str(params["operator_optimized"]),
        "--e2e-perf-baseline",
        str(params["e2e_perf_baseline"]),
        "--e2e-perf-optimized",
        str(params["e2e_perf_optimized"]),
        "--output",
        str(output_path),
    ]
    for key, flag in (
        ("unit_accuracy", "--unit-accuracy"),
        ("e2e_accuracy", "--e2e-accuracy"),
        ("ttft_limit_ms", "--ttft-limit-ms"),
        ("noise_band_pct", "--noise-band-pct"),
        ("op_mfu_baseline", "--op-mfu-baseline"),
        ("op_mfu_optimized", "--op-mfu-optimized"),
    ):
        if params.get(key) is not None:
            args += [flag, str(params[key])]

    result = deps.scripts.run(
        REPORT_SKILL,
        "e2e_projection_report.py",
        args,
        timeout_sec=params.get("timeout_sec", 600),
        log_path=deps.run_dir / f"round-{round_no}" / "report.log",
    )
    if not result.ok:
        return failed(f"折算报告生成失败：{result.error_summary()}", ERROR_SCRIPT)
    if not _nonempty(output_path):
        return failed(
            "折算报告生成返回成功，但产物为空"
            "——先核对 report.log 的输出，再重跑",
            ERROR_CONTRACT,
        )

    rel = output_path.relative_to(deps.run_dir).as_posix()
    return succeeded(artifacts=[artifact(rel, "projection_report")])


# ---------------------------------------------------------------- 终报（收口内联）

# 基线段延迟行的汇总键（刀⑤）：与 bench._LATENCY_KEYS 的产出形（``f"{label}_median_ms"``）
# 一致——此处只读不产，不 import 私有名；键形漂移由用例钉住（test_executors
# 对 benchmark._LATENCY_KEYS 逐键对账）。
_LATENCY_SUMMARY_KEYS = ("ttft_median_ms", "tpot_median_ms", "itl_median_ms")
_LATENCY_LABELS = {
    "ttft_median_ms": "TTFT",
    "tpot_median_ms": "TPOT",
    "itl_median_ms": "ITL",
}

# 限制与 caveat 段的基线注记位（刀② (f) 落档、刀⑤ 接读）：键名与
# baseline.json 常驻键一致，标签是给终报读者看的落点说明。
_BASELINE_NOTE_FIELDS = (
    ("perf_outlier_note", "离群轮处置"),
    ("json_layout_bridge", "布局口径桥"),
    ("ttft_gate_note", "延迟锚降级"),
)


def _baseline_metric_lines(baseline: dict[str, Any]) -> list[str]:
    """入：``baseline`` 基线摘要对象。出：基线段的多指标行（延迟中位＋稳健带）。

    刀② (f) 把延迟聚合与稳健带随 baseline.json 落档时说过「终报可按无注记
    占位」——本函数就是那个读方。延迟块缺席或逐键为空＝「未量到」如实写：
    终报是收口快照，这面量没量本身就是读者要知道的事实，不猜值也不缺行。
    """
    latency = baseline.get("latency")
    latency = latency if isinstance(latency, dict) else {}
    cells: list[str] = []
    measured = False
    for key in _LATENCY_SUMMARY_KEYS:
        value = latency.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            cells.append(f"{_LATENCY_LABELS[key]} {float(value):g} ms")
            measured = True
        else:
            cells.append(f"{_LATENCY_LABELS[key]} 未量到")
    lines = [
        "- 延迟中位："
        + (
            " / ".join(cells)
            if measured
            else "未量到（基线汇总无延迟聚合——旧代码产物或缺键）"
        )
    ]
    if baseline.get("metric_stage") in ("stable", "total"):
        lines.append(f"- 性能统计口径：{baseline['metric_stage']}")
    band = baseline.get("noise_band_pct")
    lines.append(
        f"- 稳健噪声带：±{float(band):g}%（IQR/MAD 宽者）"
        if isinstance(band, (int, float)) and not isinstance(band, bool)
        else "- 稳健噪声带：未量到（基线汇总无稳健带——旧代码产物）"
    )
    return lines


def _domain_skip_lines(run_dir: Path) -> list[str]:
    """终报跳过名单段：读事件流里的 ``domain_agent_skipped``（发车时刻逐名
    落账）——零事件＝段整体缺席（全跑/老 run，无话不说）。"""
    skipped: list[str] = []
    events_path = run_dir / "events" / "events.jsonl"
    try:
        with events_path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                if (
                    isinstance(record, dict)
                    and record.get("type") == "domain_agent_skipped"
                ):
                    slot = str((record.get("payload") or {}).get("slot") or "")
                    if slot and slot not in skipped:
                        skipped.append(slot)
    except OSError:
        return []
    if not skipped:
        return []
    return [
        "",
        "## 域 agent 跳过名单",
        "",
        f"- 用户指定跳过：{', '.join(skipped)}",
    ]


def _post_run_lines(run_dir: Path) -> list[str]:
    """Render terminal verifier receipts; never interpret them as routing verdicts."""
    lines = []
    root = run_dir / "post-run-verification"
    for directory in sorted(root.glob("*")):
        for item, label in (("accuracy", "精度"), ("performance", "性能")):
            path = directory / f"{item}.json"
            receipt = _read_json_dict(path)
            if not receipt:
                continue
            if receipt.get("placeholder"):
                state = "历史占位"
            elif receipt.get("cleanup_confirmed") is not True:
                state = "清场待确认"
            else:
                state = receipt.get("status", "unknown")
            candidate = receipt.get("candidate_id") or "无候选"
            values = []
            for key, unit in (("accuracy_pct", "%"), ("throughput_median", " token/s"), ("elapsed_sec", " s")):
                value = receipt.get(key)
                if type(value) in {int, float}:
                    values.append(f"{value:.2f}{unit}")
            if item == "performance" and receipt.get("metric_stage") in ("stable", "total"):
                values.insert(0, receipt["metric_stage"])
            readings = f"（{', '.join(values)}）" if values else ""
            lines.append(f"- {receipt.get('slot') or 'domain'} / {candidate} / {label}："
                         f"{state}{readings}，[{path.name}]({path.relative_to(run_dir).as_posix()})")
    return ["", "## 调优后置验证", "", *lines] if lines else []


def _kernel_deliveries(run_dir: Path) -> list[tuple[str, dict[str, Any]]]:
    """出：KERNEL agent 各次调用的交卷件（``(工作区名, kernel_result)``，
    按工作区名升序）。

    工作区＝``kernel/c{宏周期}-r{调用次}``（见
    :func:`~tuner.domains.brief.kernel_round_dir`）；
    以 ``kernel_result.json`` 为存在判据——没交卷的调用不入段。
    """
    base = run_dir / "kernel"
    if not base.is_dir():
        return []
    found: list[tuple[str, dict[str, Any]]] = []
    for entry in sorted(base.iterdir(), key=lambda p: p.name):
        if not entry.is_dir():
            continue
        result = _read_json_dict(entry / "kernel_result.json")
        if result is not None:
            found.append((entry.name, result))
    return found


def _quant_base_lines(run_dir: Path) -> list[str]:
    """终报"量化底座"段（11-25 R2）：后续 role 实际用的模型是谁。

    三段口径必须写在报告里，否则读终报的人无法判断"这份收益是在哪个模型上量的"：

    * 有记账件＝量化底座生效（模型路径/量化方式/落地方式/量化配置指纹）；
    * 无记账件但 quant 工作区在场＝**未启用量化底座**（agent 没交出可用权重，
      后续 role 已回落原始 FP 模型——回落是静默的，报告必须点名）；
    * quant 根本没跑＝不提这一段（存量 run / 被跳过）。
    """
    from tuner import delivery

    record = delivery.load_base(run_dir)
    if record is not None:
        quantization = record.get("quantization") or "（未声明）"
        files = record.get("files_sha256") or {}
        tokenizer = "随权重" if record.get("tokenizer_included") else "沿用原模型目录"
        config = record.get("quant_config") or {}
        lines = [
            "",
            "## 量化底座（state/delivered-model.json）",
            "",
            f"- 模型路径：`{record.get('model_path_rel') or record.get('model_path')}`",
            f"- 量化方式：{quantization}",
            f"- 落地方式：{record.get('artifact_mode') or '—'}"
            f"（{len(files)} 个文件，逐文件 sha256 记账）",
            f"- 分词器：{tokenizer}",
        ]
        if isinstance(config.get("sha256"), str) and config["sha256"]:
            lines.append(
                f"- 量化配置：`{config.get('path')}`（sha256 {config['sha256'][:12]}…）"
            )
        lines.append(
            "- 口径：后续 role 的全部读数都在**这份量化权重**上测得；原始 FP 基线"
            "仍是 BASELINE 段那份，两者不可混读。"
        )
        return lines

    if (run_dir / "domains" / "quant").is_dir():
        return [
            "",
            "## 量化底座",
            "",
            "- **未启用**：quant 未交出可用的量化权重，后续 role 已回落原始 FP 模型"
            "（`resolved.model_path`）。原因见 `domains/quant/**/result.json` 与 "
            "collect 任务 metrics 的 `model_delivery.reason`。",
        ]
    return []


def _final_compose_lines(run_dir: Path) -> list[str]:
    """Report which role deliveries FINAL_BENCH actually measured."""
    path = run_dir / "final_bench" / "composition.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(data, dict):
        return []
    roles = data.get("roles") or {}
    lines = ["", "## FINAL_BENCH delivery composition (final_bench/composition.json)", ""]
    for role in ("quant", "kernel", "hyperparam"):
        entry = roles.get(role) or {}
        status = entry.get("status") or "unknown"
        detail = ""
        if role == "quant" and entry.get("model_path"):
            detail = f" model=`{entry['model_path']}` quantization={entry.get('quantization')}"
        elif role == "kernel" and status == "collected":
            detail = " (current runtime, installation not rechecked)"
        elif role == "kernel" and entry.get("receipt"):
            detail = f" receipt=`{entry['receipt']}`"
        elif role == "hyperparam" and entry.get("result"):
            detail = f" result=`{entry['result']}` status={entry.get('status')}"
        lines.append(f"- {role}: **{status}**{detail}")
    warnings = _warning_lines(data)
    if warnings:
        lines.append("")
        lines.append("Warnings:")
        lines.extend(f"- {item}" for item in warnings)
    lines.append("")
    lines.append(
        "FINAL_BENCH measurements below use `final_bench/resolved.json`, which is "
        "the composition of these role deliveries (not the frozen baseline config)."
    )
    return lines


def _kernel_delivery_lines(
    run_dir: Path, deliveries: list[tuple[str, dict[str, Any]]]
) -> list[str]:
    """终报 KERNEL agent 交付段：交卷状态＋提案＋**声明**读数＋产物指路。

    此前终报只认老内置算子流程的三个路径（``state/verdict-N.json``／
    ``round-N/round-N.json``／``round-N/hotspots.json``），而 impl=agent 的
    产出全在自己工作区（``kernel/c0-r1/`` 下的 kernel_result.json、
    evidence/、e2e/）——于是 agent 跑完并交了候选的 run，终报三处全报空、
    读起来像"什么都没干出来"（真机实锤：盘上有 12 轮 E2E 与完整归因，
    终报却写"零 E2E 轮形态""无归因产物"）。

    **claimed_summary 一律标注为声明**：它是 agent 自报，不是脊柱判定
    （契约 §2.2「claims 与 measurements 两列分记，权威 E2E 在脊柱侧账本」）
    ——故不进 frontmatter 的 ``cumulative_gain_pct``（那个键的语义是脊柱
    判定的累计收益），只在本段如实标明出处。
    """
    if not deliveries:
        return []
    lines = ["", "## KERNEL agent 交付（kernel/<工作区>/kernel_result.json）", ""]
    for workspace, result in deliveries:
        status = str(result.get("status") or "—")
        lines.append(f"### {workspace}（status: {status}）")
        lines.append("")
        detail = result.get("status_detail")
        if isinstance(detail, str) and detail.strip():
            lines.append(f"- 交卷说明：{detail.strip()}")
        proposals = proposal_refs(result)
        lines.append(f"- 提案数：{len(proposals)}")
        for ref in proposals:
            if isinstance(ref, str) and ref.strip():
                lines.append(f"  - `{workspace}/{ref}`")
        claimed = result.get("claimed_summary")
        claimed = claimed if isinstance(claimed, dict) else {}
        delta = claimed.get("claimed_e2e_delta_pct")
        has_delta = isinstance(delta, (int, float)) and not isinstance(delta, bool)
        # 空串也算缺席：agent 按噪声带纪律不声明时会把这些键填空/填 null，
        # 旧判据只挡 None，空串照样进来渲染出一行全是破折号的"声明"
        has_any_claim = has_delta or any(
            isinstance(value, str) and value.strip()
            for value in claimed.values()
        )
        if has_any_claim:
            lines.append(
                "- **agent 声明**（claim，非脊柱判定）："
                f"best={claimed.get('best_proposal_id') or '—'}"
                f"，E2E 增量 {f'{float(delta):+.2f}%' if has_delta else '未声明'}"
                f"，参照 {claimed.get('claimed_vs') or '—'}"
            )
        elif proposals and str(result.get("status") or "") in ("completed", "partial"):
            # 交了提案、却整段 claim 空＝agent 测过但按噪声带纪律不作声明
            # （真机实锤：pooled median +5.46% 落 6.18% 噪声带内，agent 诚实
            # 留空）。照旧渲染会写成"best=— E2E 增量 未声明 参照 —"，读起来
            # 像根本没测——那恰好把 agent 的诚实显示成了失职
            lines.append(
                "- **agent 声明**：按噪声带纪律**未作收益声明**（已测但读数落"
                "噪声带内，非未测）——实测读数见上方交卷说明与 E2E 测量产物"
            )
        # 产物指路：agent 自己落的归因/测量/精度件（存在即点名——读终报的人
        # 不该为了找成果去翻目录）
        workspace_dir = run_dir / "kernel" / workspace
        for rel, label in (
            ("evidence/prof", "归因产物"),
            ("e2e/perf", "E2E 测量"),
            ("e2e/golden/golden_compare.json", "精度比对"),
            ("evidence/perf_ledger.json", "测量账本"),
            ("evidence/iteration_log.json", "迭代账"),
        ):
            target = workspace_dir / rel
            if target.exists():
                lines.append(f"- {label}：`kernel/{workspace}/{rel}`")
        # 收尾空行：多次调用（c0-r1/c0-r2…）之间要断开，markdown 才不把
        # 下一个 ### 标题粘在上一段的列表里
        lines.append("")
    return lines


def _non_operator_lines(
    hotspots: list[tuple[int, dict[str, Any]]], *, kernel_delivered: bool = False
) -> list[str]:
    """入：``hotspots`` 各轮候选池（轮号升序）。出：N 路径告知段。

    归因声明 ``non_operator`` 的发现（通信占比高、并行策略层瓶颈一类）超出
    算子轮射程——run 收口不是发现沉没，终报显式交棒给策略层。无发现也明写
    「无非算子发现记录」：段落缺席与「查过、没有」在读者眼里是两回事。
    现阶段照实汇编现有键（布尔声明）；C1/C2 的 disposition 字段进场后升级为
    含未选候选的策略层去向建议。

    【被吸收 selected 点名（11-08 验证窗裁小刀、run A round-4 真机样本）】
    close_non_operator 吸收的轮里可能有 status=selected 的条目——会话流水线
    遗留派发的选型（run A 实锤：select-0011 CausalConv1d 1.41% 刚 succeeded、
    analyze 宣告 non_operator 即 close；定性＝宣告优先＝设计正形，但选型资产
    不该沉默沉在 hotspots.json 里）。该轮逐条点名：close 吸收不是判死（本 run
    未进 rejected 桶）、新 run 可复选——读终报者据此决定要不要把这块资产带进
    下一局。分数照录、噪声带判读归读者（run A 样本 1.41% 落噪声带内＝即便
    延迟一轮也读不出真增益，「延迟一轮」价值不存在系验证窗 DB 直读定谳）。
    """
    lines = ["", "## 未纳入算子路径的发现（各轮 hotspots.json 汇编）", ""]
    found = [number for number, data in hotspots if data.get("non_operator")]
    if not hotspots:
        # impl=agent 的归因产物在 agent 工作区，不落 round-N/hotspots.json——
        # 照旧说"无归因产物"会与盘上事实矛盾
        lines.append(
            "本 run 的归因产物在 KERNEL agent 工作区（见「KERNEL agent 交付」"
            "段的归因产物指路）——脊柱侧无 round-N/hotspots.json 汇编面。"
            if kernel_delivered
            else "无非算子发现记录（无归因产物——run 未产出 hotspots.json）。"
        )
    elif not found:
        lines.append("无非算子发现记录（各轮归因均未声明 non_operator）。")
    else:
        for number, data in hotspots:
            if not data.get("non_operator"):
                continue
            lines.append(
                f"- round-{number}：归因声明瓶颈非算子类"
                "（超出算子调优射程，移交策略层/部署层处置）"
            )
            for item in data.get("candidates") or []:
                if not isinstance(item, dict) or item.get("status") != "selected":
                    continue
                op = str(item.get("op") or "?")
                score = item.get("score_pct")
                shown = f"{op}（score_pct {score}）" if score is not None else op
                lines.append(
                    f"  - 另有已选型未做候选 {shown}：被本轮 close 吸收"
                    "（未判死，新 run 可复选）"
                )
    return lines


def _final_bench_section(run_dir: Path) -> list[str]:
    """出：终报的「优化后终测」只读段（SDD §11 / D5）。

    全部读 ``final_bench/baseline.json``，零 LLM；产物缺席（baseline-only 收口
    从未进入 FINAL_BENCH）如实说明、不猜值；frontmatter 三键不动。终测超门限
    只记录，段内写明「仅记录」，判定面不据此拦任何东西。
    """
    lines = ["", "## 优化后终测（final_bench/baseline.json）", ""]
    data = _read_json_dict(run_dir / "final_bench" / "baseline.json")
    if data is None:
        if (run_dir / "final_bench").is_dir():
            lines.append("未取得完整终测汇总，无法据此判断优化效果。")
        else:
            lines.append("本 run 未做优化后终测（final_bench/baseline.json 不在盘上）。")
        return lines

    def shown(value: Any, suffix: str = "") -> str:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return f"{float(value):+.{1}f}{suffix}" if suffix else f"{float(value):g}"
        return "—"

    gpqa = data.get("gpqa") if isinstance(data.get("gpqa"), dict) else {}
    within = data.get("accuracy_within_threshold")
    lines += [
        f"- 终测吞吐中位数：{shown(data.get('throughput_median'))}"
        f"（vs 基线 {shown(data.get('throughput_delta_pct'), '%')}）",
        f"- 终测精度：{shown(gpqa.get('accuracy_pct'))}"
        f"（vs 基线 {shown(data.get('accuracy_drift_pp'), 'pp')}）",
        f"- 精度轮数：{data.get('accuracy_rounds_used') or '—'}；"
        + ("闭环（|Δ| ≤ 门限）" if within is True
           else "超门限（仅记录，不拦截）" if within is False else "—"),
        f"- 测量口径：噪声带 {shown(data.get('noise_band_pct'))}%"
        f" / 阈值 {shown(data.get('noise_band_limit_pct'))}%"
        + (f"；测量时间 {data['measured_at']}" if data.get("measured_at") else ""),
    ]
    return lines


def _caveat_lines(
    baseline: dict[str, Any] | None,
    hotspots: list[tuple[int, dict[str, Any]]],
    final_bench: dict[str, Any] | None = None,
) -> list[str]:
    """入：``baseline`` 基线摘要（可 None）、``hotspots`` 各轮候选池、
    ``final_bench`` 终测摘要（可 None）。出：限制与 caveat 段。

    现阶段三路供给、全取盘上产物：基线三注记位（刀② (f)：离群轮处置／布局
    口径桥／延迟锚降级理由——落了档而无人读的口径级偏差）＋各轮 hotspots
    注记段（刀③ 刀D：采集 rank 截断等机器面事实，schema 注释明言「给后续
    轮次与终报读」——本段就是那个读者）＋终测超门限声明（只记录，不拦截）。
    轮摘要 method_note/caveats（C1 字号面）进场后在此接通。全无时明写
    「无注记」——占位语义：段在、话没有。
    """
    entries: list[str] = []
    for label, summary in (("基线", baseline), ("终测", final_bench)):
        if isinstance(summary, dict):
            entries.extend(f"- {label}告警：{warning}" for warning in _warning_lines(summary))
    if baseline is not None:
        for key, label in _BASELINE_NOTE_FIELDS:
            note = baseline.get(key)
            if isinstance(note, str) and note.strip():
                entries.append(f"- 基线·{label}：{note}")
    if isinstance(final_bench, dict) and final_bench.get("accuracy_within_threshold") is False:
        entries.append(
            f"- 终测精度与基线差 {final_bench.get('accuracy_drift_pp', '—')} pp，"
            f"超出 {final_bench.get('accuracy_drift_threshold_pp', '—')} pp 门限"
            "——终测值如实记录，判定面不据此回退任何候选"
        )
    for number, data in hotspots:
        notes = data.get("notes")
        if not isinstance(notes, list):
            continue
        for note in notes:
            if isinstance(note, str) and note.strip():
                entries.append(f"- round-{number}·采集注记：{note}")
    lines = ["", "## 限制与 caveat", ""]
    if not entries:
        lines.append("无注记。")
        return lines
    lines.extend(entries)
    return lines


def _final_report_hotspots(run_dir: Path) -> list[tuple[int, dict[str, Any]]]:
    """入：``run_dir`` run 根目录。出：按轮号升序的 ``(轮号, 候选池)`` 列表。

    与 :func:`_final_report_rounds` 同判据（只认 ``round-<数字>/`` 下的约定
    件），但以 ``hotspots.json`` 为存在判据——close_non_operator 一类的收口
    形态有归因产物而无轮摘要，N 路径告知不能跟着轮摘要走。损坏件按在场
    处理（条目保留、数据空：fail-soft 同终报本体，异常盘面交给判定阶段报，
    快照不是校验器）。
    """
    entries: list[tuple[int, Path]] = []
    for entry in run_dir.glob("round-*"):
        if not entry.is_dir() or not (entry / "hotspots.json").is_file():
            continue
        try:
            entries.append((int(entry.name.removeprefix("round-")), entry))
        except ValueError:
            continue
    entries.sort(key=lambda item: item[0])
    return [
        (number, _read_json_dict(entry / "hotspots.json") or {})
        for number, entry in entries
    ]


def write_final_report(
    run_dir: Path, *, stop_reason: str, based_on_round: int
) -> tuple[bool, str]:
    """确定性拼装终报 ``final_report.md``（收口当刻由协调器调用）。

    入：``run_dir`` 产物根目录、``stop_reason`` 收口原因（判定结论，取
    ``decision.reason``）、``based_on_round`` 收口所依据的轮号（迁往 CLOSE 前的
    机器轮号）。出：``(是否成功落盘, 失败说明)``。**不抛异常**——终报缺失不该
    让 run 收不了口，失败说明交调用方记入 tick 的 detail 留痕。

    纯计算零 LLM 零会话，数据一律取盘上产物：baseline.json 出基线读数
    （含刀② (f) 落档的延迟中位与稳健带——基线段多指标行），
    round-N/round-N.json 出各轮裁决与读数，state/verdict-N.json 出判定推导态，
    round-N/hotspots.json 出非算子发现声明与采集注记（刀⑤ 新三段：N 路径
    告知／基线多指标／限制与 caveat）。frontmatter 三键与旧五段契约钉死
    不回归——新段只增不改。

    frontmatter 三键照旧契约，但由收口代码拼装而非任何撰写方填——``stop_reason``
    与 ``based_on_round`` 是判定的结论，交撰写方填会让它有机会写成另一个数；
    ``cumulative_gain_pct`` 取判定 derived_state 的累计收益，判定文件缺席（非判定
    入口的收口形态，如 close_non_operator）时照旧契约留空。

    本函数是终报的**唯一写方**：原 ``report.final`` 是活死条目——目录有条目、
    执行器有注册，但 CLOSE 不在任何角色的阶段承接面里，无人能提案；0.5B run
    收口后协调器零事件，终报从未生成。
    """
    try:
        verdict = _read_json_dict(
            run_dir / "state" / f"verdict-{based_on_round}.json"
        )
        derived = verdict.get("derived_state") if verdict else None
        derived = derived if isinstance(derived, dict) else {}
        baseline = _read_json_dict(run_dir / "baseline" / "baseline.json")
        final_bench = _read_json_dict(run_dir / "final_bench" / "baseline.json")

        def _pct(value: Any) -> str:
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return f"{float(value):+.1f}%"
            return "—"

        cumulative = derived.get("cumulative_gain_vs_baseline_pct")
        if isinstance(cumulative, (int, float)) and not isinstance(cumulative, bool):
            cumulative = round(float(cumulative), 1)
        effective_round = derived.get("current_effective_round")
        effective_text = (
            f"round-{effective_round}"
            if isinstance(effective_round, int)
            and not isinstance(effective_round, bool)
            and effective_round > 0
            else "基线（无 keep 轮）"
        )

        lines: list[str] = [
            "---",
            f"stop_reason: {stop_reason}",
            f"based_on_round: {based_on_round}",
            f"cumulative_gain_pct: {'' if cumulative is None else cumulative}",
            "---",
            "",
            f"# 调优终报：{run_dir.name}",
            "",
            f"- 收口原因：{stop_reason}",
            f"- 依据轮次：round-{based_on_round}",
            f"- 累计收益（vs 基线）：{_pct(cumulative)}",
        ]

        # 判定结论：判定文件缺席时如实说明而非猜——close_non_operator 一类的
        # 收口本就不经判定入口，缺文件是正常形态
        if verdict is not None:
            # max_rounds=None＝不设上限（11-06 skill 对齐口径）——如实渲染「不设」
            max_rounds = derived.get("max_rounds")
            max_rounds_text = "不设" if max_rounds is None else str(max_rounds)
            lines += [
                "",
                f"## 判定结论（state/verdict-{based_on_round}.json）",
                "",
                f"- 判定动作：{verdict.get('action', '未知')}",
                f"- 判定理由：{verdict.get('reason', '')}",
                f"- 已完成轮数：{derived.get('rounds_completed', '—')}"
                f" / max_rounds={max_rounds_text}",
                f"- 当前生效轮：{effective_text}",
                f"- 连续无进展轮：{derived.get('consecutive_no_gain', '—')}",
            ]
        else:
            lines += [
                "",
                "## 判定结论",
                "",
                f"state/verdict-{based_on_round}.json 不在盘上——本次收口不经"
                "判定入口（如 close_non_operator），累计收益无从取数、frontmatter"
                "该键留空。",
            ]
            if _kernel_deliveries(run_dir):
                # impl=agent 形态：候选级 keep/rollback 全在 agent 单元内，
                # 脊柱不逐支判定故无 verdict 件；但"无脊柱判定"≠"没有成果"
                lines.append("")
                lines.append(
                    "本 run 走 KERNEL agent 形态：候选级判定在 agent 单元内完成，"
                    "脊柱侧不产出 verdict 件。交付面见「KERNEL agent 交付」段"
                    "——该段的读数是 agent **声明**，未经脊柱判定，故不进 "
                    "frontmatter 的 cumulative_gain_pct。"
                )

        if baseline is not None:
            lines += [
                "",
                "## 基线（baseline/baseline.json）",
                "",
                f"- 吞吐中位数：{baseline.get('throughput_median', '—')}"
                f"（{baseline.get('metric', 'output_throughput')}）",
                f"- 测量时间：{baseline.get('measured_at') or '未知'}",
            ]
            lines += _baseline_metric_lines(baseline)
        else:
            lines += ["", "## 基线", "", "baseline/baseline.json 不在盘上。"]

        # D5：终测读数是终报唯一没覆盖的「实测读数」段，只读盘上产物、不改
        # frontmatter 三键；产物缺席时如实写「未做」，不猜值（G-15）
        lines += _final_bench_section(run_dir)

        rounds = _final_report_rounds(run_dir)
        hotspots = _final_report_hotspots(run_dir)
        kernel_deliveries = _kernel_deliveries(run_dir)
        lines += [
            "",
            "## 各轮读数（round-N/round-N.json）",
            "",
            "| 轮 | 状态 | 裁决 | 吞吐中位数 | vs 基线 | vs 上次生效 | 精度 | 可比 |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for number, data in rounds:
            e2e = data.get("e2e") if isinstance(data.get("e2e"), dict) else {}
            lines.append(
                f"| {number} | {data.get('status', '—')} |"
                f" {data.get('action') or '待裁决'} |"
                f" {e2e.get('throughput_median', '—')} |"
                f" {_pct(e2e.get('gain_vs_baseline_pct'))} |"
                f" {_pct(e2e.get('gain_vs_last_effective_pct'))} |"
                f" {'pass' if e2e.get('precision_pass') else 'FAIL'} |"
                f" {'是' if e2e.get('comparable', True) else '否'} |"
            )
        if not rounds:
            # 「这里没有」与「这个 run 没测过」是两回事：impl=agent 的测量落在
            # agent 自己工作区，照旧说"零 E2E 轮形态"就是与盘上事实矛盾
            lines.append(
                "（无 round-N/round-N.json——本 run 的 E2E 测量在 KERNEL agent"
                " 工作区，见「KERNEL agent 交付」段）"
                if kernel_deliveries
                else "（无 round-N/round-N.json——零 E2E 轮形态）"
            )

        lines += _kernel_delivery_lines(run_dir, kernel_deliveries)
        lines += _quant_base_lines(run_dir)
        lines += _final_compose_lines(run_dir)

        # 刀⑤ 三段之二：N 路径告知（汇编 hotspots 的 non_operator 声明）与
        # 限制与 caveat（基线注记位＋采集注记）。数据源全在盘上，段常驻
        # 不静默缺——「查过、没有」与「没这回事」在读者眼里是两回事。
        lines += _non_operator_lines(
            hotspots, kernel_delivered=bool(kernel_deliveries)
        )
        lines += _caveat_lines(baseline, hotspots, final_bench)

        lines += _domain_skip_lines(run_dir)
        lines += _post_run_lines(run_dir)
        from tuner.round_budget import finalize_usage, summary, progress_lines
        try:
            finalize_usage(run_dir, stop_reason)
            round_summary = summary(run_dir)
            if round_summary is not None:
                lines += ["", "## 轮次与时间预算", "", *progress_lines(round_summary)]
        except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
            logging.getLogger(__name__).warning("终报预算核账告警：%s", exc)
            lines += ["", f"轮次与时间预算未核实：{exc}"]

        lines += ["", "## 产物索引", ""]
        if baseline is not None:
            lines.append("- baseline/baseline.json")
        if final_bench is not None:
            lines.append("- final_bench/baseline.json")
        if verdict is not None:
            lines.append(f"- state/verdict-{based_on_round}.json")
        for number, _data in rounds:
            lines.append(f"- round-{number}/round-{number}.json")
            if (run_dir / f"round-{number}" / "projection_report.md").is_file():
                lines.append(f"- round-{number}/projection_report.md")
        for number, _data in hotspots:
            lines.append(f"- round-{number}/hotspots.json")
        for workspace, _result in kernel_deliveries:
            lines.append(f"- kernel/{workspace}/kernel_result.json")
        if (run_dir / "state" / "delivered-model.json").is_file():
            lines.append("- state/delivered-model.json")
            delivered = _read_json_dict(run_dir / "state" / "delivered-model.json") or {}
            rel = delivered.get("model_path_rel")
            if isinstance(rel, str) and rel:
                lines.append(f"- {rel}/（量化底座，逐文件 sha256 见记账件）")

        path = run_dir / "final_report.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return True, ""
    except Exception as exc:  # fail-soft：终报缺失不该让 run 收不了口
        return False, f"{type(exc).__name__}: {exc}"


# ---------------------------------------------------------------- 内部


def _prediction_files(value: Any) -> list[str]:
    """入：``value`` 预测文件列表、单个路径，或 golden 清单文件的路径；列表项
    同样可以是清单——底座法把多份基线 golden 以清单列表传入，每份都要按清单
    展开成预测文件，否则清单文件本体会被当预测文件喂给判读端。
    出：预测文件路径列表；无法解析时为空列表。
    """
    if isinstance(value, list):
        files: list[str] = []
        for item in value:
            files.extend(_prediction_files(item))
        return files
    if not value:
        return []
    path = Path(str(value))
    if path.is_file() and path.suffix == ".json":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return [str(path)]
        if isinstance(data, dict) and isinstance(data.get("predictions"), list):
            return [str(p) for p in data["predictions"]]
    return [str(path)]


def _throughput_median(path: Path) -> float | None:
    """入：``path`` 性能汇总文件。出：吞吐中位数；文件不可读或字段缺失时为 None。"""
    try:
        data = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return None
    value = data.get("throughput_median") if isinstance(data, dict) else None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _combined_noise_band(
    baseline_perf: dict[str, Any], round_perf: dict[str, Any]
) -> float | None:
    """入：基线与本轮的 perf 汇总。出：两侧稳健噪声带的宽者；任一侧量不出为 None。

    比较的两侧各带一份测量噪声，判读带须盖住两边——取宽者是保守侧（带内增益
    本就判不了收益）。任一侧 ``noise_band_pct`` 缺席（旧代码产物）即整体缺席：
    半边带拦不住跨窗解读，不硬造。
    """
    values: list[float] = []
    for summary in (baseline_perf, round_perf):
        # 代际门（SDD §12）：实测带只在新旧两侧都声明 ``measured`` 时参与判读。
        # 协议代际没翻之前，基线实测带只有展示/归因价值，不得激活候选轮 keep 门
        # ——否则一次紧带的基线就会悄悄改变收益判定。
        if summary.get("noise_band_generation") != "measured":
            return None
        value = summary.get("noise_band_pct")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            values.append(float(value))
    if len(values) < 2:
        return None
    return round(max(values), 2)


def _comparison_basis(
    baseline_perf: dict[str, Any], round_perf: dict[str, Any]
) -> str | None:
    """入：基线与本轮的 perf 汇总。出：``same_serving_session`` / ``cross_session``。

    同服同窗（两侧服务会话戳全同）＝会话态方差天然扣除，增益读数可直接判；
    跨窗（任一侧换过会话）＝读数间夹着会话间方差，解读须带 caveat（判定面记
    进 derived_state）。任一侧无戳（旧代码产物）＝量不到，返回 None——同窗与否
    不猜。单侧内 restart_detected 的会话混杂由 comparability 面拦（判不可比），
    不在本键的语义里。
    """
    session_sets: list[set[tuple[Any, Any]]] = []
    for summary in (baseline_perf, round_perf):
        entries = summary.get("serving_sessions")
        if not isinstance(entries, list) or not entries:
            return None
        idents = {
            (entry.get("pid"), entry.get("started_at"))
            for entry in entries
            if isinstance(entry, dict)
        }
        if not idents:
            return None
        session_sets.append(idents)
    return (
        "same_serving_session"
        if session_sets[0] == session_sets[1]
        else "cross_session"
    )


def _baseline_sessions_compatible(
    perf_session: Any, gpqa_session: Any
) -> bool:
    """入：perf/gpqa 各自落档的服务会话身份。出：两者是否可共存于一份基线。

    会话身份由 id 表达，允许附加说明不同。GPQA 按冻结配方重起后可换 id，
    perf 单侧重起仍视作反向漂移。
    """
    if perf_session == gpqa_session:
        return True
    if (isinstance(perf_session, dict) and isinstance(gpqa_session, dict)
            and perf_session.get("id") and perf_session["id"] == gpqa_session.get("id")
            and (perf_session.get("relaunched") is True) == (gpqa_session.get("relaunched") is True)):
        logging.getLogger(__name__).warning("基线服务 ID 一致，忽略会话附加字段差异")
        return True
    return (
        isinstance(perf_session, dict) and isinstance(gpqa_session, dict)
        and gpqa_session.get("relaunched") is True
        and perf_session.get("relaunched") is not True
    )


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    """入：``path`` JSON 文件。出：解析后的对象；不可读或非对象时为 None。"""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _final_report_rounds(run_dir: Path) -> list[tuple[int, dict[str, Any]]]:
    """入：``run_dir`` run 根目录。出：按轮号升序的 ``(轮号, 轮摘要)`` 列表。

    与判定库 collect 同判据：只认 ``round-<数字>/round-<数字>.json``；轮摘要
    缺失或损坏的轮跳过（终报是收口快照不是校验器，异常盘面交给判定阶段报）。
    """
    entries: list[tuple[int, Path]] = []
    for entry in run_dir.glob("round-*"):
        if not entry.is_dir() or not (entry / f"{entry.name}.json").is_file():
            continue
        try:
            entries.append((int(entry.name.removeprefix("round-")), entry))
        except ValueError:
            continue
    entries.sort(key=lambda item: item[0])
    return [
        (number, _read_json_dict(entry / f"{entry.name}.json") or {})
        for number, entry in entries
    ]


def _last_effective_throughput(run_dir: Path, round_no: int) -> float | None:
    """入：``run_dir`` run 根目录、``round_no`` 当前轮号。
    出：上一次裁决为保留的轮次的吞吐；没有这样的轮次时为 None（此时以基线为准）。
    """
    for index in range(round_no - 1, 0, -1):
        path = run_dir / f"round-{index}" / f"round-{index}.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict) or data.get("action") != "keep":
            continue
        value = (data.get("e2e") or {}).get("throughput_median")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


def _gain_pct(current: float, reference: float) -> float:
    """入：``current`` 本轮吞吐、``reference`` 参照吞吐。
    出：相对参照的收益百分比，保留两位小数；参照为 0 时返回 0。
    """
    if not reference:
        return 0.0
    return round((current - reference) / reference * 100.0, 2)


def _nonempty(path: Path) -> bool:
    """入：``path`` 文件路径。出：文件是否存在且非空。"""
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _load_resolved(deps: ExecutorDeps) -> dict[str, Any] | None:
    """入：``deps`` 共用依赖。出：``baseline/resolved.json`` 的内容；不可读时为 None。"""
    return _read_json_dict(deps.run_dir / "baseline" / "resolved.json")


def _env_captured_at(scope_dir: Path) -> str | None:
    """入：``scope_dir`` 基线目录。出：环境快照的 ``captured_at``；不可读时为 None。

    基线新鲜度（④）的取时来源：快照与吞吐数字同一场测量落盘，故它的采集时间
    就是"基线测于何时"最贴身的答案。读不到不猜——年龄门按"量不到"放行。
    """
    try:
        data = json.loads((scope_dir / "env_snapshot.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    captured = data.get("captured_at") if isinstance(data, dict) else None
    return str(captured) if captured else None


def register(registry: Any, deps: ExecutorDeps) -> None:
    """入：``registry`` 执行器注册表、``deps`` 共用依赖。出：无（登记本模块的动作）。"""
    registry.register(
        "report.baseline_summary", lambda ctx: baseline_summary(ctx, deps)
    )
    registry.register("report.perf_aggregate", lambda ctx: perf_aggregate(ctx, deps))
    registry.register("report.accuracy_aggregate", lambda ctx: accuracy_aggregate(ctx, deps))
    registry.register("report.golden_compare", lambda ctx: golden_compare(ctx, deps))
    registry.register("report.round_summary", lambda ctx: round_summary(ctx, deps))
    registry.register("report.projection", lambda ctx: projection(ctx, deps))
