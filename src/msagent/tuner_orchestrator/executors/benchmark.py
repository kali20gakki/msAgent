"""整网基准测试的执行器（BASELINE 与 E2E_VALIDATE 阶段）。

三个动作：

- ``bench.golden`` 以 golden 模式跑一次问答数据集，产出逐请求预测结果，供精度比对。
- ``bench.perf`` 以 perf 模式跑一次性能测试，并调用 ``parse_aisbench_result.py``
  把 AISBench 原始产物归一化为单轮结果 JSON。
- ``bench.aggregate`` 读取同一范围下的多轮单轮结果，取吞吐中位数，写出该范围的
  度量汇总。

单轮 perf 结果落在 ``<范围>/e2e/perf/`` 下，阶段门禁据该目录的文件数判断轮次是否
足够（硬要求 3 轮，中位数方有意义），故每次 ``bench.perf`` 只跑一轮，由协调器重复
派发，而非在执行器内循环。

AISBench 把结果写入工作目录下以时间戳命名的子目录，目录名无法预先推算。故执行前
记录已有子目录，执行后取新增者作为本次产物位置。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from statistics import median
from typing import Any

from msagent.tuner_orchestrator.executors.base import (
    ERROR_CONTRACT,
    ERROR_ENVIRONMENT,
    ERROR_SCRIPT,
    ExecutorDeps,
    aisbench_env,
    artifact,
    failed,
    succeeded,
)
from msagent.tuner_orchestrator.tasks.model import RunnerContext, TaskResult

__all__ = ["aggregate", "golden", "perf", "register", "scope_dir"]

E2E_SKILL = "vllm-operator-e2e-test"
# 吞吐指标名：AISBench 归一化结果中的输出 token 吞吐
THROUGHPUT_KEY = "output_throughput"

# 稳态样本数下限。低于此值时中位数由个别请求主导（N=2 时任一异常请求即偏移 50%），
# 不足以作为收益判定的基准。此为保守下限而非统计推导值，可按负载特征调整。
MIN_STABLE_SAMPLES = 10


def scope_dir(run_dir: Path, params: dict[str, Any]) -> Path:
    """入：``run_dir`` run 根目录、``params`` 任务参数（``scope`` 为 ``baseline``
    或轮号）。
    出：该范围的产物目录。基线存于 ``baseline/``，各轮存于 ``round-N/``。
    """
    scope = params.get("scope", "baseline")
    if scope == "baseline":
        return run_dir / "baseline"
    return run_dir / f"round-{int(scope)}"


def _aisbench_args(
    resolved: dict[str, Any], params: dict[str, Any], *, mode: str = "perf"
) -> list[str]:
    """入：``resolved`` 已解析配置、``params`` 任务参数（可覆盖同名项）、``mode``
    运行模式（``golden`` / ``perf`` / ``pressure``）。
    出：传给 ``gen_aisbench_cmd.py`` 的公共参数列表（服务地址、模型名与路径）。

    已解析配置把性能口径放在 ``aisbench_args["perf"]`` 嵌套段内（请求数、并发、
    输入输出长度、种子等），故须展开后再取——只看顶层会一项都拿不到，使脚本全部
    落到自身默认值，跑出与配置不符的请求数与并发。

    **该嵌套段只用于 perf 与 pressure**：golden 要求并发固定 1（批内组合的数值
    微扰会破坏逐字复现），把性能口径的并发传给它会静默削弱精度底座的可比性；
    其请求数也应取数据集全量而非性能口径的请求数。
    """
    args_source = resolved.get("aisbench_args")
    base: dict[str, Any] = dict(args_source) if isinstance(args_source, dict) else {}
    nested = base.pop("perf", None)
    if mode != "golden" and isinstance(nested, dict):
        # 嵌套段优先级低于顶层显式值，高于脚本默认值
        base = {**nested, **base}
    base.update({k: v for k, v in params.items() if k in base or k in _PASSTHROUGH})

    args: list[str] = []
    for key in ("host", "port", "model_name", "model_path", "model_task"):
        value = base.get(key)
        if value is not None:
            args += [f"--{key.replace('_', '-')}", str(value)]
    for key in _PASSTHROUGH:
        value = base.get(key)
        if value is not None:
            args += [f"--{key.replace('_', '-')}", str(value)]
    return args


# 可由任务参数透传给 gen_aisbench_cmd.py 的基准参数
_PASSTHROUGH = (
    "max_out_len",
    "num_prompts",
    "num_warmups",
    "input_len",
    "output_len",
    "batch_size",
    "request_rate",
    "temperature",
    "seed",
)


def _new_run_dir(work_dir: Path, before: set[str]) -> Path | None:
    """入：``work_dir`` AISBench 工作目录、``before`` 执行前已存在的子目录名集合。
    出：本次新增的时间戳目录（多个时取名称最大者，即最新一次）；无新增时为 None。
    """
    if not work_dir.is_dir():
        return None
    created = sorted(
        p for p in work_dir.iterdir() if p.is_dir() and p.name not in before
    )
    return created[-1] if created else None


def _run_aisbench(
    mode: str,
    context: RunnerContext,
    deps: ExecutorDeps,
    work_dir: Path,
    extra_args: list[str],
) -> tuple[Path | None, TaskResult | None]:
    """以指定模式执行一次 AISBench。

    入：``mode`` 运行模式（``golden`` / ``perf`` / ``pressure``）、``work_dir``
    AISBench 输出根目录、``extra_args`` 模式特有参数。
    出：``(本次输出的时间戳目录, 失败结果)``；成功时后者为 None，失败时前者为 None。
    """
    params: dict[str, Any] = context.task.params
    resolved = params.get("resolved") or _load_resolved(deps)
    if not isinstance(resolved, dict):
        return None, failed(
            "缺少已解析配置，无法构造基准命令"
            "——先跑 op.baseline 生成 baseline/resolved.json，再重提本任务",
            ERROR_CONTRACT,
        )

    work_dir.mkdir(parents=True, exist_ok=True)
    before = {p.name for p in work_dir.iterdir() if p.is_dir()}

    args = [
        "--mode",
        mode,
        "--work-dir",
        str(work_dir),
        "--exec",
        *_aisbench_args(resolved, params, mode=mode),
        *extra_args,
    ]
    # AISBench 环境激活命令取自配置的 aisbench 段（动作参数显式给出时优先）。
    # 此前只从动作参数读，而动作参数没有产出方——于是用户在 e2e_config.yaml 里配的
    # env_cmd 从未到达这里：AISBench 装在独立 conda 环境时，压测命令不会先 source
    # 那条激活命令，表现为"装了却跑不起来"。
    env_cmd, _ = aisbench_env(resolved, params)
    if env_cmd:
        args += ["--env-cmd", env_cmd]

    result = deps.scripts.run(
        E2E_SKILL,
        "gen_aisbench_cmd.py",
        args,
        timeout_sec=params.get("timeout_sec"),
        log_path=work_dir / "aisbench.log",
    )
    if not result.ok:
        return None, failed(
            f"{mode} 模式基准执行失败：{result.error_summary()}", ERROR_SCRIPT
        )

    produced = _new_run_dir(work_dir, before)
    if produced is None:
        return None, failed(
            f"{mode} 模式执行返回成功，但 {work_dir} 下未出现新的结果目录"
            "——先核对 aisbench.log 与 work-dir 参数是否指到同一处，再重跑",
            ERROR_CONTRACT,
        )
    return produced, None


def golden(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """以 golden 模式跑一次问答数据集。

    入：``context.task.params`` 需含 ``custom_dataset_path``（问答 jsonl），
    支持 ``scope``（``baseline`` 或轮号）、``repeat``（本次采样序号，决定产物
    文件名，缺省 1）与 ``resolved``。
    出：成功时产物为 ``<范围>/e2e/accuracy/golden.r{序号}.json``，内容为本次
    预测文件清单；指标含预测文件数。

    预测结果是多个文件构成的目录，无法整体登记哈希，故写出清单文件作为该动作的
    产物，精度比对再按清单读取明细。序号化落点（关联项 3）：固定路径覆盖写会使
    多轮采样互冲——第 N 份覆盖第 N-1 份，基线只剩一份清单，判读端「多基线两两
    互比建底座」的分支成死代码，底座一致率只能拿缺省值充数。
    """
    params: dict[str, Any] = context.task.params
    dataset = params.get("custom_dataset_path")
    if not dataset:
        return failed(
            "golden 模式缺少 custom_dataset_path"
            "——提案里带上 custom_dataset_path（问答 jsonl 路径）后重提",
            ERROR_CONTRACT,
        )

    base = scope_dir(deps.run_dir, params)
    work_dir = base / "e2e" / "accuracy" / "raw"
    produced, error = _run_aisbench(
        "golden", context, deps, work_dir, ["--custom-dataset-path", str(dataset)]
    )
    if error is not None:
        return error
    assert produced is not None

    # 两条推理轨的落盘扩展名不同：本地轨写 .json，API 轨（服务型模型走的那条）
    # 写 .jsonl。glob 的后缀匹配不含前缀语义，``*.json`` 命中不了 ``.jsonl``，
    # 故两者都要找。去重后排序，保证清单顺序稳定。
    predictions = sorted(
        set(produced.rglob("predictions/*/*.json"))
        | set(produced.rglob("predictions/*/*.jsonl"))
    )
    if not predictions:
        # 先判服务是否可连：度量打到一个没在监听的端口时，表现与"产物缺失"相同，
        # 但真因完全不同（真机实测：服务被外部停掉后 resume，golden 连败四次却
        # 只报产物缺失）。故在报缺件前先核服务存活。
        unreachable = _service_unreachable(
            deps, params.get("resolved") or _load_resolved(deps)
        )
        if unreachable:
            return failed(unreachable, ERROR_ENVIRONMENT)
        return failed(
            f"{produced} 下未找到预测结果文件"
            "——先核对 aisbench.log 里推理是否真跑成，再重跑",
            ERROR_CONTRACT,
        )

    repeat = int(params.get("repeat", 1))
    index_path = base / "e2e" / "accuracy" / f"golden.r{repeat}.json"
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(
        json.dumps(
            {
                "mode": "golden",
                "run_dir": str(produced),
                "dataset": str(dataset),
                "predictions": [str(p) for p in predictions],
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    rel = index_path.relative_to(deps.run_dir).as_posix()
    return succeeded(
        artifacts=[artifact(rel, "golden_index")],
        metrics={"prediction_files": len(predictions)},
    )


def perf(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """以 perf 模式跑一轮性能测试并归一化结果。

    入：``context.task.params`` 支持 ``scope``、``repeat``（本轮序号，决定产物文件
    名）与各项基准参数。
    出：成功时产物为 ``<范围>/e2e/perf/r{序号}.json``，指标含该轮吞吐；
    归一化结果缺少吞吐字段时判失败——没有吞吐的性能产物无法参与中位数计算。
    """
    params: dict[str, Any] = context.task.params
    base = scope_dir(deps.run_dir, params)
    work_dir = base / "e2e" / "perf" / "raw"

    # 在压测前取负载快照：压测自身会抬高负载，事后取到的是被自己影响后的值
    load_snapshot = host_load()
    produced, error = _run_aisbench("perf", context, deps, work_dir, [])
    if error is not None:
        return error
    assert produced is not None

    repeat = int(params.get("repeat", 1))
    output_path = base / "e2e" / "perf" / f"r{repeat}.json"
    parsed = deps.scripts.run(
        E2E_SKILL,
        "parse_aisbench_result.py",
        ["--run-dir", str(produced), "--output", str(output_path)],
        output_path=output_path,
        timeout_sec=params.get("parse_timeout_sec", 300),
        log_path=work_dir / "aisbench.log",
    )
    if not parsed.ok:
        return failed(f"性能结果归一化失败：{parsed.error_summary()}", ERROR_SCRIPT)

    normalized = parsed.output
    if isinstance(normalized, dict) and load_snapshot is not None:
        normalized["host_load"] = load_snapshot
        output_path.write_text(
            json.dumps(normalized, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    if not isinstance(normalized, dict) or normalized.get(THROUGHPUT_KEY) is None:
        unreachable = _service_unreachable(
            deps, params.get("resolved") or _load_resolved(deps)
        )
        if unreachable:
            return failed(unreachable, ERROR_ENVIRONMENT)
        return failed(
            f"归一化结果缺少 {THROUGHPUT_KEY} 字段，无法参与中位数计算"
            "——先核对 aisbench.log 里压测是否真跑成，再重跑",
            ERROR_CONTRACT,
        )

    # 稳态样本数门禁：stable_stage 只统计在飞并发维持在上限附近的那段请求，样本
    # 过少时中位数由个别请求主导，失去统计意义。这类失效**不报错**——一个基于两个
    # 请求算出的"吞吐基线"看起来完全正常，而后续所有收益判定都建立在它之上，故在
    # 此拦住。门槛可由 min_stable_samples 调整，0 表示不检查。
    floor = int(params.get("min_stable_samples", MIN_STABLE_SAMPLES))
    sample_count = normalized.get("stable_sample_count")
    if floor > 0 and sample_count is not None and int(sample_count) < floor:
        return failed(
            f"稳态样本仅 {sample_count} 个（低于 {floor}），中位数无统计意义。"
            "通常因并发上限配置与实际负载不匹配，使稳态窗口过窄；"
            "请核对 aisbench.perf 的 batch_size 与 num_prompts",
            ERROR_CONTRACT,
        )

    rel = output_path.relative_to(deps.run_dir).as_posix()
    return succeeded(
        artifacts=[artifact(rel, "perf_round")],
        metrics={
            "repeat": repeat,
            "throughput": normalized[THROUGHPUT_KEY],
            "stable_sample_count": sample_count,
            "stable_confidence_ok": normalized.get("stable_confidence_ok"),
            "failed_requests": normalized.get("failed_requests"),
            "host_load": load_snapshot,
        },
        evidence=[{"path": rel, "fields": [THROUGHPUT_KEY, "stable_sample_count"]}],
    )


def aggregate(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """汇总同一范围的多轮性能结果。

    入：``context.task.params`` 支持 ``scope`` 与 ``min_rounds``（最少轮次，默认 3）。
    出：成功时产物为 ``<范围>/e2e/perf_summary.json``，含吞吐中位数、各轮吞吐与
    离散度；轮次不足或存在缺吞吐的轮次时判失败。

    离散度（极差相对中位数的百分比）一并记录：实测跨轮噪声可达 7% 以上，判定阈值
    的可信度取决于它。
    """
    params: dict[str, Any] = context.task.params
    base = scope_dir(deps.run_dir, params)
    perf_dir = base / "e2e" / "perf"
    min_rounds = int(params.get("min_rounds", 3))

    files = sorted(perf_dir.glob("*.json")) if perf_dir.is_dir() else []
    if len(files) < min_rounds:
        return failed(
            f"{perf_dir} 下仅 {len(files)} 轮结果，少于要求的 {min_rounds} 轮"
            f"——先跑满 {min_rounds} 轮 perf 再重提本汇总",
            ERROR_CONTRACT,
        )

    throughputs: list[float] = []
    round_loads: list[float] = []
    for path in files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return failed(
                f"{path.name} 不可读：{exc}"
                "——先核对该轮结果文件是否损坏，必要时重跑该轮",
                ERROR_CONTRACT,
            )
        value = data.get(THROUGHPUT_KEY) if isinstance(data, dict) else None
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return failed(
                f"{path.name} 缺少数值型 {THROUGHPUT_KEY}"
                "——重跑该轮使产出完整读数后再提汇总",
                ERROR_CONTRACT,
            )
        throughputs.append(float(value))
        load = data.get("host_load") if isinstance(data, dict) else None
        if isinstance(load, dict) and load.get("loadavg_1m") is not None:
            round_loads.append(float(load["loadavg_1m"]))

    center = median(throughputs)
    spread_pct = (
        (max(throughputs) - min(throughputs)) / center * 100.0 if center else 0.0
    )

    summary_path = base / "e2e" / "perf_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(
            {
                "throughput_median": center,
                "throughput_rounds": throughputs,
                "rounds": len(throughputs),
                "spread_pct": round(spread_pct, 2),
                "metric": THROUGHPUT_KEY,
                # 各轮的整机负载。离散度偏大时，它是判断"是否环境所致"的第一手
                # 依据——同一口径在负载悬殊的时段测出的吞吐本不可直接相比。
                "host_loadavg_rounds": round_loads or None,
                "sources": [p.relative_to(deps.run_dir).as_posix() for p in files],
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    rel = summary_path.relative_to(deps.run_dir).as_posix()
    return succeeded(
        artifacts=[artifact(rel, "perf_summary")],
        metrics={
            "throughput_median": center,
            "rounds": len(throughputs),
            "spread_pct": round(spread_pct, 2),
            "host_loadavg_rounds": round_loads or None,
        },
        evidence=[{"path": rel, "fields": ["throughput_median", "throughput_rounds"]}],
    )


def host_load() -> dict[str, Any] | None:
    """出：度量时刻的整机负载快照；取不到时为 None。

    共享机器上的环境负载会直接影响在飞并发的稳定性，而稳态窗口正是按在飞并发
    划定的——同一口径在负载 20 与负载 2 下测出的吞吐不可直接相比。记录它使这类
    差异事后可辨：否则白天测的基线与凌晨测的复验轮比对时，环境差异会被当成优化
    收益。此处只记录不判断，门槛需要积累数据后才有依据。
    """
    if sys.platform == "win32":
        return None  # Windows 无该接口（开发期兼容，Linux 为目标平台）
    try:
        one, five, fifteen = os.getloadavg()
    except OSError:
        return None
    return {
        "loadavg_1m": round(one, 2),
        "loadavg_5m": round(five, 2),
        "loadavg_15m": round(fifteen, 2),
        "cpu_count": os.cpu_count(),
    }


def _service_unreachable(
    deps: ExecutorDeps, resolved: dict[str, Any] | None
) -> str | None:
    """入：``deps`` 共用依赖、``resolved`` 已解析配置。
    出：服务不可用的原因描述；服务正常时为 None。

    依次核对进程存活与健康端点——两者都可能单独失效：PID 文件在而进程已死，
    或进程在而服务未就绪。
    """
    port = int((resolved or {}).get("port") or 0)
    if port > 0 and not deps.service_ok(port):
        manager = deps.services
        own_service = manager is not None and manager.read_pid() is not None
        extra = (
            "本 run 的 serve.pid 仍在但服务无响应，见 serve.log"
            if own_service
            else "本 run 未持有服务（可能已被外部停止），resume 会重新启动它"
        )
        return (
            f"推理服务端口 {port} 不可连或未就绪（/v1/models 无响应），"
            f"度量结果不可信。{extra}"
        )
    return None


def _load_resolved(deps: ExecutorDeps) -> dict[str, Any] | None:
    """入：``deps`` 共用依赖。出：``baseline/resolved.json`` 的内容；不可读时为 None。"""
    path = deps.run_dir / "baseline" / "resolved.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def register(registry: Any, deps: ExecutorDeps) -> None:
    """入：``registry`` 执行器注册表、``deps`` 共用依赖。出：无（登记本模块的动作）。"""
    registry.register("bench.golden", lambda ctx: golden(ctx, deps))
    registry.register("bench.perf", lambda ctx: perf(ctx, deps))
    registry.register("bench.aggregate", lambda ctx: aggregate(ctx, deps))
