"""汇总产物的执行器（E2E_VALIDATE 与 CLOSE 阶段）。

三个动作：

- ``report.golden_compare`` 调用 ``compare_aisbench_predictions.py`` 比对基线与
  优化后的逐请求预测，给出精度是否通过。
- ``report.round_summary`` 组装 ``round-N/round-N.json``。该文件是判定阶段的唯一
  输入，字段须严格符合约定，故组装后即按同一套校验规则自检，不合格直接判失败，
  不等到判定阶段才暴露。
- ``report.projection`` 调用 ``e2e_projection_report.py`` 生成算子收益到整网收益的
  折算报告。

收益口径有两个且都必须给出：相对基线反映累计效果，相对上次保留态反映本轮增量。
判定按后者决定保留还是回退——只看累计收益会把"本轮变差但仍高于基线"误判为有效。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from msagent.tuner_orchestrator.executors.base import (
    ERROR_CONTRACT,
    ERROR_SCRIPT,
    ExecutorDeps,
    artifact,
    failed,
    succeeded,
)
from msagent.tuner_orchestrator.state import codeid, schema
from msagent.tuner_orchestrator.tasks.model import RunnerContext, TaskResult

__all__ = [
    "baseline_summary",
    "golden_compare",
    "projection",
    "register",
    "round_summary",
]

E2E_SKILL = "vllm-operator-e2e-test"

# 构成度量口径的基准参数。这些值一旦变化，各轮数字即不再可比，故锁定后随基线存档，
# 每轮复测前与之比对。
BENCH_LOCK_KEYS = (
    "model_name",
    "model_path",
    "input_len",
    "output_len",
    "num_prompts",
    "batch_size",
    "request_rate",
    "temperature",
    "seed",
    "max_out_len",
    "model_task",
)


# 决定吞吐可比性的字段：缺任一项，改了它都会使两轮数字不可比而门禁看不出来。
# 真机实测暴露：此前 bench_lock 只含模型标识，batch_size 由 4 改 16 吞吐天差地别
# 而 EV-1 照样放行——门禁守不住它要守的东西。
CALIBER_KEYS = ("num_prompts", "batch_size", "input_len", "output_len")


def build_bench_lock(resolved: dict[str, Any]) -> dict[str, Any]:
    """入：``resolved`` 已解析配置。出：度量口径锁定字典。

    压测口径在 ``aisbench_args["perf"]`` 嵌套段内，模型标识在其顶层，故两处都要
    取——只看顶层会只锁到模型名与路径，压测参数一个都进不来。这与
    ``benchmark._aisbench_args`` 是同一处结构，此前只修了那一处。
    """
    args = resolved.get("aisbench_args")
    if not isinstance(args, dict):
        return {}
    merged: dict[str, Any] = {}
    nested = args.get("perf")
    if isinstance(nested, dict):
        merged.update(nested)
    merged.update({k: v for k, v in args.items() if k != "perf"})
    lock = {key: merged[key] for key in BENCH_LOCK_KEYS if key in merged}
    # 指标名一并锁定：换了统计指标，数值本身就不是同一个量
    lock["metric"] = "output_throughput"
    return lock


def baseline_summary(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """组装基线摘要。

    入：``context.task.params`` 支持 ``resolved``（已解析配置，缺省时从
    ``baseline/resolved.json`` 读取）与 ``golden_consistency``（底座一致率）。
    出：成功时产物为 ``baseline/baseline.json``，含吞吐中位数、度量口径锁定、
    底座一致率与 ``measured_at``（基线测于何时，取环境快照的 captured_at——
    基线新鲜度门 ④ 的读时来源）；缺性能汇总或口径参数不全时判失败。

    该文件是后续所有轮次的参照：收益相对它计算，口径与它比对。故口径锁定必须在
    此刻完整落盘——事后无法复原当时用的是哪组基准参数。
    """
    params: dict[str, Any] = context.task.params
    baseline_dir = deps.run_dir / "baseline"

    throughput = _throughput_median(baseline_dir / "e2e" / "perf_summary.json")
    if throughput is None:
        return failed(
            "缺少基线性能汇总：baseline/e2e/perf_summary.json"
            "——先跑满基线 perf 轮并汇总，再重提本任务",
            ERROR_CONTRACT,
        )

    resolved = params.get("resolved") or _load_resolved(deps)
    if not isinstance(resolved, dict):
        return failed(
            "缺少已解析配置，无法锁定度量口径"
            "——先跑 op.baseline 生成 baseline/resolved.json，再重提本任务",
            ERROR_CONTRACT,
        )
    bench_lock = build_bench_lock(resolved)
    if not bench_lock:
        return failed(
            "已解析配置缺少基准参数，度量口径无从锁定"
            "——在 e2e 配置里补上基准参数后重跑",
            ERROR_CONTRACT,
        )
    absent = [key for key in CALIBER_KEYS if key not in bench_lock]
    if absent:
        return failed(
            f"度量口径缺少决定吞吐可比性的字段：{'、'.join(absent)}——"
            "锁不住这些参数，后续轮次改了压测口径也无从发现；"
            "在 e2e 配置里补上所缺字段后重跑",
            ERROR_CONTRACT,
        )

    payload = {
        "throughput_median": throughput,
        "bench_lock": bench_lock,
        "golden_baseline_consistency": params.get("golden_consistency"),
        "metric": "output_throughput",
        # 基线测于何时（④ 基线新鲜度）。取基线环境快照的 captured_at——那是
        # 与这组吞吐数字同一场测量的时间，比文件 mtime 可靠（mv/cp 会改 mtime）。
        # 快照缺失（老 run / 未采）时为 None：年龄门读到 None 按"量不到"放行，
        # 不拿猜的时间拦人
        "measured_at": _env_captured_at(baseline_dir),
    }

    rel = "baseline/baseline.json"
    errors = schema.validate_baseline(payload, path=rel)
    if errors:
        return failed(
            "组装的基线摘要不符合约定：" + "；".join(str(e) for e in errors)
            + "——按所列字段修正后重提",
            ERROR_CONTRACT,
        )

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
        },
        evidence=[{"path": rel, "fields": ["throughput_median", "bench_lock"]}],
    )


def golden_compare(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """比对基线与优化后的预测结果。

    入：``context.task.params`` 需含 ``baseline``（基线预测文件列表或清单路径）与
    ``optimized``（优化后预测，缺省时只校验基线自洽）；支持 ``round_no``。
    出：成功时产物为 ``round-N/e2e/accuracy/golden_compare.json``，指标含是否通过
    与不一致条数。精度不通过**不判任务失败**——这是有效的业务结论，须落盘供判定
    阶段读取；任务失败仅指比对本身没跑成。
    """
    params: dict[str, Any] = context.task.params
    round_no = int(params.get("round_no", context.task.round_no))
    baselines = _prediction_files(params.get("baseline"))
    if not baselines:
        return failed(
            "缺少基线预测文件"
            "——先跑 golden 生成基线预测，再带上 baseline 清单重提",
            ERROR_CONTRACT,
        )

    output_path = (
        deps.run_dir / f"round-{round_no}" / "e2e" / "accuracy" / "golden_compare.json"
    )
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
        log_path=deps.run_dir
        / f"round-{round_no}"
        / "e2e"
        / "accuracy"
        / "compare.log",
    )
    compared = result.output
    if not isinstance(compared, dict):
        return failed(f"精度比对未产出结果：{result.error_summary()}", ERROR_SCRIPT)

    rel = output_path.relative_to(deps.run_dir).as_posix()
    # 只读脚本实产键（115修 C）：此前首选的 ``pass`` 键从无产出方，单配对模式
    # 脚本又不写 ``passed``——一律折叠成 False，一轮字面全对也被记成精度回归
    # （115 E2E 停泊链的一环）。缺 ``passed``＝灰带判不了，按缺省 False 走保守侧
    passed = bool(compared.get("passed", False))
    return succeeded(
        artifacts=[artifact(rel, "golden_compare")],
        metrics={
            "precision_pass": passed,
            "mismatch_count": compared.get("mismatch_count"),
        },
        evidence=[{"path": rel, "fields": ["passed", "match_rate", "mismatch_count"]}],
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
        return failed(
            "组装的轮次产物不符合约定：" + "；".join(str(e) for e in errors)
            + "——按所列字段修正后重提",
            ERROR_CONTRACT,
        )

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
            "warnings": warnings,
        },
        evidence=[{"path": rel, "fields": ["e2e"]}],
    )


def projection(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """生成算子收益到整网收益的折算报告。

    入：``context.task.params`` 需含 ``op``（算子名）、``operator_baseline`` 与
    ``operator_optimized``（算子级结果）、``e2e_perf_baseline`` 与
    ``e2e_perf_optimized``（整网性能结果）；支持 ``unit_accuracy``、
    ``e2e_accuracy``、``ttft_limit_ms``、``noise_band_pct``、``round_no``。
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
    ):
        if params.get(key) is not None:
            args += [flag, str(params[key])]

    result = deps.scripts.run(
        E2E_SKILL,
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


# ---------------------------------------------------------------- 内部


def _prediction_files(value: Any) -> list[str]:
    """入：``value`` 预测文件列表、单个路径，或 golden 清单文件的路径。
    出：预测文件路径列表；无法解析时为空列表。
    """
    if isinstance(value, list):
        return [str(v) for v in value]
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
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    value = data.get("throughput_median") if isinstance(data, dict) else None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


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
    path = deps.run_dir / "baseline" / "resolved.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _env_captured_at(scope_dir: Path) -> str | None:
    """入：``scope_dir`` 基线目录。出：环境快照的 ``captured_at``；不可读时为 None。

    基线新鲜度（④）的取时来源：快照与吞吐数字同一场测量落盘，故它的采集时间
    就是"基线测于何时"最贴身的答案。读不到不猜——年龄门按"量不到"放行。
    """
    try:
        data = json.loads((scope_dir / "env_snapshot.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    captured = data.get("captured_at") if isinstance(data, dict) else None
    return str(captured) if captured else None


def register(registry: Any, deps: ExecutorDeps) -> None:
    """入：``registry`` 执行器注册表、``deps`` 共用依赖。出：无（登记本模块的动作）。"""
    registry.register(
        "report.baseline_summary", lambda ctx: baseline_summary(ctx, deps)
    )
    registry.register("report.golden_compare", lambda ctx: golden_compare(ctx, deps))
    registry.register("report.round_summary", lambda ctx: round_summary(ctx, deps))
    registry.register("report.projection", lambda ctx: projection(ctx, deps))
