"""KERNEL 槽位任务书物化：进场时从基线、画像和运行配置装配委任状。"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

from tuner.domains import brief as dbrief
from tuner.domains.result import delivery_status, proposal_refs
from tuner.phases import model as pm

__all__ = [
    "KERNEL_RESULT_NAME",
    "materialize_kernel_brief",
]

KERNEL_RESULT_NAME = "kernel_result.json"


def _json_or_none(path: Path) -> dict[str, Any] | None:
    """出：JSON 解析结果；文件缺席/坏件＝None（装配层按缺关键面处置）。"""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return float(value) if math.isfinite(value) else None
    except OverflowError:
        return None


def _optix_throughput(result_path: Path) -> float | None:
    """只读本次交付。被拒绝的候选也有 judge.value，不能当成胜选读数。"""
    result = _json_or_none(result_path) or {}
    proposals = proposal_refs(result)
    if delivery_status(result) not in ("completed", "partial") or not proposals:
        return None
    workspace = result_path.parent
    decision = _json_or_none(workspace / "evidence/workflow/decision.json") or {}
    if decision.get("selected") is not True:
        return None
    ref = decision.get("proposal")
    if ref is None and len(proposals) == 1:
        ref = proposals[0]
    if not isinstance(ref, str) or ref not in proposals:
        return None
    judge = decision.get("judge")
    value = _number(judge.get("value")) if isinstance(judge, dict) else None
    if value is not None and value > 0:
        return value

    # 回执缺读数时，只取同一提案的输出 token/s，不能用请求吞吐 throughput。
    try:
        path = (workspace / ref).resolve()
        if not path.is_relative_to(workspace.resolve()):
            return None
    except (OSError, ValueError, RuntimeError):
        return None
    proposal = _json_or_none(path) or {}
    validation = proposal.get("internal_validation")
    observed = validation.get("observed") if isinstance(validation, dict) else None
    if isinstance(observed, dict):
        for key in ("generate_speed", "winner"):
            value = _number(observed.get(key))
            if value is not None and value > 0:
                return value
    return None


def _kernel_metrics(
    previous_phase: str | None, previous_result: str | None, perf: dict[str, Any]
) -> dict[str, float]:
    if previous_phase == pm.BASELINE:
        throughput = _number(perf.get("throughput_median"))
        if throughput is not None and throughput > 0:
            latency = perf.get("latency")
            if isinstance(latency, dict):
                # Kernel 复用时要求延迟非负。异常读数按缺测处理，保留吞吐和其他有效轴。
                latency = {
                    key: value
                    for key, raw in latency.items()
                    if (value := _number(raw)) is not None and value >= 0
                }
            return dbrief.baseline_axes(throughput, latency)
    elif previous_phase == pm.DOMAIN_HYPERPARAM and previous_result:
        throughput = _optix_throughput(Path(previous_result))
        if throughput is not None:
            return {dbrief.DEFAULT_MAXIMIZE_AXIS: throughput}
    # Quant 只测精度。缺测或前序不明时不回填原始模型的读数。
    return {}


def materialize_kernel_brief(
    *,
    run_dir: Path | str,
    resolved: dict[str, Any],
    params: dict[str, Any],
    macro_cycle: int,
    invocation_no: int,
    entry: str,
    code_id: str,
    previous_phase: str | None = pm.BASELINE,
    previous_result: str | None = None,
    time_budget: dict[str, float] | None = None,
    prior_artifacts: tuple[str, ...] = (),
    prior_state: str | None = None,
    prior_private_state: str | None = None,
    prior_workspace: str | None = None,
) -> Path:
    """入：``run_dir`` run 根、``resolved`` 已解析配置、``params`` run 级参数、
    ``macro_cycle`` 宏周期号、``invocation_no`` KERNEL 这个槧位名自己被
    调起的第几次、``entry`` 调用形态（first/reloop）、``code_id`` 码面
    指纹、``time_budget`` run 级时间账（None＝不设预算墙）。
    出：kernel brief 落盘路径。

    前序性能可缺省。previous_result 只指向前序角色，prior_state 还可能
    指向 Kernel 自己上一次调用的结果，不能混用。
    """
    run_dir = Path(run_dir)
    perf = _json_or_none(run_dir / "baseline" / "e2e" / "perf_summary.json") or {}
    metrics = _kernel_metrics(previous_phase, previous_result, perf)
    if not metrics and previous_phase != pm.DOMAIN_QUANT:
        logging.getLogger(__name__).warning("Kernel 前序 %s 无可用整网吞吐，传空指标", previous_phase)
    noise_band = _number(perf.get("noise_band_pct"))
    if perf.get("baseline_protocol") == "aisbench-subagent/v1" or noise_band is None or noise_band < 0:
        noise_band = 2.0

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

    # 延迟 SLO 只作用于 hyperparam（OptiX）：kernel 不感知 TTFT/TPOT 上限，
    # 也不派生无回退轴——kernel 只管吞吐与精度，服务参数约束归 hyperparam。
    latency_slo: dict[str, float] = {}
    no_regression_axes: tuple[str, ...] = ()

    # 策展目录（run 根/kernel_context/）：测试计划书（kernel_context.json——
    # 隔离源码树/文件清单/cases/测量命令/独立 reference）与其引用件由操作者
    # 预先摆入；每文件同时进 shared_evidence.prior_artifacts 与 read_only_paths
    # （kernel agent 的 context.evidence_reference 两面都查）。此目录可选；
    # 普通模型任务使用冻结配置中的源码与负载，不依赖预制算子计划。
    artifacts: list[str] = list(prior_artifacts)
    curated = run_dir / "kernel_context"
    if curated.is_dir():
        artifacts.extend(
            str(item) for item in sorted(curated.rglob("*")) if item.is_file()
        )
    # 只从调用方的配置与历史调用传递读取范围，不探测/放行整个安装目录。
    # ``tokenizer`` 是 resolver 落盘的键（``tokenizer_path`` 是历史别名，两读）。
    read_only = [str(value) for key in (
        "vllm_ascend_root", "vllm_root", "model_path", "tokenizer", "tokenizer_path",
    ) if isinstance((value := resolved.get(key)), str) and value.strip()]
    knowledge = resolved.get("knowledge", {})
    if isinstance(knowledge, dict) and knowledge.get("enabled", True) is True:
        checker = str(Path(__file__).resolve().parents[3] / "knowledge/operator_kb/selfcheck.py")
        if isinstance(checker, str) and Path(checker).is_absolute():
            read_only.append(str(Path(checker).parent))
        # Invalid optional KB settings are diagnosed by the host adapter, not a launch failure.
    aisbench = resolved.get("aisbench_args") or {}
    for value in (aisbench.get("model_path"), aisbench.get("custom_dataset_path"),
                  params.get("custom_dataset_path"), prior_workspace):
        if isinstance(value, str) and value.strip() and value not in read_only:
            read_only.append(value)

    # 租约不设上限（11-26）：KERNEL 也不按墙钟截断，brief 的
    # ``process.deadline_wall_clock_s`` 恒写 null。``window_s`` 只剩
    # ``time_budget`` 面（run 级预算，不是租约）的最小可跑窗核对——没有
    # time_budget 面就不做任何窗口强制。
    from tuner.round_budget import read_plan
    plan = read_plan(run_dir)
    if plan is not None and plan.get("version") == 1 and time_budget is not None:
        from tuner.domains.registry import builtin_registry
        registry = builtin_registry()
        # kernel 可能被 --skip-domains 跳过（量化前置后"只跑量化"是常用调试
        # 跑法）——不在场时不参与 reserve 计算，不能直接解引用 None。
        reserve = sum(
            entry.min_run_window_s
            for s in plan["allocations"]
            if s != "kernel" and (entry := registry.entry_for(s)) is not None
        )
        window_s = int(time_budget["remaining_disposable_s"] - reserve)
        kernel_entry = registry.entry_for("kernel")
        if kernel_entry is not None and window_s < kernel_entry.min_run_window_s:
            logging.getLogger(__name__).warning(
                "旧版计划预计 Kernel 可用 %ss，低于建议值 %ss，仍按原预算执行",
                window_s, kernel_entry.min_run_window_s,
            )

    # 租借凭证（分型退役后恒为租借型）：授卡/授服务端口——卡号/端口解析
    # 复用域槽位同一套单源解析器（生成器内部解析器直用，再写一份必然漂移）。
    # 租约传 None＝不设上限（凭证键位保留、值为 null）。
    grant = dbrief.lease_from_resolved(resolved, None)
    # 量化底座（11-25 R2）：链首 quant 交卷后，kernel 的模型身份/起服 argv
    # 统一切到量化权重；读侧白名单由生成器同处补齐（base_read_only）。
    from tuner import delivery

    from tuner.execution import freeze_recipe
    model_base = delivery.load_base(run_dir)
    _, recipe = freeze_recipe(run_dir, resolved, model_base)
    sources = dbrief.DomainBriefSources(
        run_dir=str(run_dir),
        slot=dbrief.KERNEL_SLOT,
        macro_cycle=int(macro_cycle),
        round_no=int(invocation_no),
        resolved=resolved,
        env_versions=_json_or_none(run_dir / "baseline" / "env_versions.json") or {},
        npu_type=npu_type,
        baseline_metrics=metrics,
        noise_band_pct=float(noise_band),
        deadline_wall_clock_s=None,
        max_turns=int(params["agent_max_turns"]) if params.get("agent_max_turns") is not None else None,
        code_id=str(code_id or ""),
        latency_slo=latency_slo,
        no_regression_axes=no_regression_axes,
        time_budget=time_budget,
        prior_artifacts=tuple(artifacts),
        read_only_paths=tuple(read_only),
        prior_state=prior_state,
        prior_private_state=prior_private_state,
        model_base=model_base,
        recipe_ref=str(recipe),
        entry=entry,
        result_name=KERNEL_RESULT_NAME,
        grant=grant,
    )
    brief = dbrief.build_domain_brief(sources)
    workspace = dbrief.kernel_round_dir(run_dir, int(macro_cycle), int(invocation_no))
    workspace.mkdir(parents=True, exist_ok=True)
    path = workspace / "kernel_brief.json"
    path.write_text(
        json.dumps(brief, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return path
