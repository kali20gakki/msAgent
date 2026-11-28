"""整网基准测试的执行器（BASELINE 与 E2E_VALIDATE 阶段）。

三个动作：

- ``bench.golden`` 以 golden 模式跑一次问答数据集，产出逐请求预测结果，供精度比对。
- ``bench.perf`` 以 perf 模式跑一次性能测试，并调用 ``parse_aisbench_result.py``
  把 AISBench 原始产物归一化为单轮结果 JSON（随测盖服务会话戳）。
- ``bench.aggregate`` 读取同一范围下的多轮单轮结果，取吞吐中位数与稳健噪声带
  （弃 warmup 首轮、IQR/MAD 定带、离群轮注记、延迟中位聚合、重启检测），写出
  该范围的度量汇总。

单轮 perf 结果落在 ``<范围>/e2e/perf/`` 下，阶段门禁据该目录的文件数判断轮次是否
足够（硬要求 3 轮，中位数方有意义），故每次 ``bench.perf`` 只跑一轮，由协调器重复
派发，而非在执行器内循环。

AISBench 把结果写入工作目录下以时间戳命名的子目录，目录名无法预先推算。故执行前
记录已有子目录，执行后取新增者作为本次产物位置。
"""

from __future__ import annotations

import json
import os
import re
import statistics
import sys
from pathlib import Path
from statistics import median
from typing import Any

from domain_agents.common.model_service.plan import PlanError, validate_plan
from tuner.executors.base import (
    ERROR_CONTRACT,
    ERROR_ENVIRONMENT,
    ERROR_SCRIPT,
    ExecutorDeps,
    aisbench_env,
    artifact,
    failed,
    succeeded,
)
from tuner.tasks.model import RunnerContext, TaskResult

__all__ = ["aggregate", "golden", "perf", "register", "scope_dir"]

E2E_SKILL = "aisbench-model-benchmark"
# 吞吐指标名：AISBench 归一化结果中的输出 token 吞吐
THROUGHPUT_KEY = "output_throughput"

# 稳态样本数下限。低于此值时中位数由个别请求主导（N=2 时任一异常请求即偏移 50%），
# 不足以作为收益判定的基准。此为保守下限而非统计推导值，可按负载特征调整。
MIN_STABLE_SAMPLES = 10

# 弃 warmup 首轮的轮件数门槛：达到才弃（弃后仍 >=3 轮入统计），少于则全量入统计
WARMUP_DROP_MIN_ROUNDS = 4

# 归一化 MAD 的常量（正态假设下 MAD*1.4826 ≈ 标准差）；IQR/MAD 定带共用
MAD_SCALE = 1.4826

# 聚合的延迟指标：轮件键 -> 汇总键（跨轮取中位，刀② (f) 多指标聚合）
_LATENCY_KEYS = (
    ("ttft", "median_ttft_ms"),
    ("tpot", "median_tpot_ms"),
    ("itl", "median_itl_ms"),
)


def scope_dir(run_dir: Path, params: dict[str, Any]) -> Path:
    """入：``run_dir`` run 根目录、``params`` 任务参数（``scope`` 为 ``baseline``
    或轮号；域弧逐支测量另带 ``measure_tag``——同一轮内多提案各自的测量子目录，
    tag＝提案 id）。
    出：该范围的产物目录。基线存于 ``baseline/``，各轮存于 ``round-N/``；带
    ``measure_tag`` 时为 ``round-N/<tag>/``（域弧提案逐支测量：一轮多提案
    共享轮号、测量件各自隔离——perf/golden/aggregate 同 scope＋tag 取件
    不互串；``report.golden_compare`` 走 ``run_dir / scope`` 直拼路径，喂
    ``scope="round-N/<tag>"`` 即同位，无本刀面）。
    """
    scope = params.get("scope", "baseline")
    if scope == "baseline":
        return run_dir / "baseline"
    base = run_dir / f"round-{int(scope)}"
    tag = params.get("measure_tag")
    if tag:
        return base / str(tag)
    return base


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
    if resolved.get("deployment") is not None:
        endpoint = validate_plan(resolved["deployment"])["endpoint"]
        frozen = {"host": endpoint["host"], "port": endpoint["port"], "model_name": endpoint["model"]}
        for key, value in frozen.items():
            if key in params and str(params[key]) != str(value):
                raise PlanError(f"benchmark {key} differs from deployment endpoint")
        base.update(frozen)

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


def _deployment_snapshot(
    deps: ExecutorDeps, resolved: dict[str, Any]
) -> dict[str, Any] | None:
    """A reachable router alone cannot prove that every compute role is ready."""
    if resolved.get("deployment") is None:
        return None
    expected = validate_plan(resolved["deployment"])
    manager = deps.service_manager().deployment_manager
    state = manager.status(health=True)
    if state["state"] != "ready":
        raise PlanError("model deployment is not fully ready; see baseline/deployment/service.json")
    actual = validate_plan(state["deployment"])
    # Container discovery may have added an ID/image to a name-only input.
    for old, current in zip(expected["nodes"], actual["nodes"]):
        if old.get("container"):
            current["container"] = {
                k: v for k, v in current["container"].items() if k in old["container"]
            }
    for plan in (expected, actual):
        plan.pop("health_timeout_seconds", None)
        plan.pop("lease_seconds", None)
    if actual != expected:
        raise PlanError("benchmark recipe differs from registered deployment")
    if manager.clock() >= state["deadline_epoch"]:
        raise PlanError("deployment lease expired before measurement")
    return state


def _deployment_identity(snapshot: dict[str, Any] | None) -> dict[str, Any] | None:
    if snapshot is None:
        return None
    fields = (
        "pid", "pgid", "start", "supervisor_pid", "supervisor_start",
        "pid_namespace", "hostname",
    )
    return {
        "session_id": snapshot["session_id"],
        "plan_sha256": snapshot["plan_sha256"],
        "services": {
            key: {field: row.get(field) for field in fields}
            for key, row in snapshot["receipts"].items()
        },
    }


def _measurement_receipt(work_dir: Path) -> dict[str, Any] | None:
    path = work_dir / "deployment-before.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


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
    for name in ("deployment-before.json", "deployment-after.json"):
        (work_dir / name).unlink(missing_ok=True)

    try:
        benchmark_args = _aisbench_args(resolved, params, mode=mode)
        deployment_before = _deployment_snapshot(deps, resolved)
    except (OSError, ValueError) as exc:
        return None, failed(f"模型测量前检查失败：{exc}", ERROR_ENVIRONMENT)
    if deployment_before is not None:
        (work_dir / "deployment-before.json").write_text(json.dumps(deployment_before, indent=2), encoding="utf-8")

    args = [
        "--mode",
        mode,
        "--work-dir",
        str(work_dir),
        "--exec",
        *benchmark_args,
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

    try:
        deployment_after = _deployment_snapshot(deps, resolved)
        if deployment_after is not None:
            (work_dir / "deployment-after.json").write_text(json.dumps(deployment_after, indent=2), encoding="utf-8")
        if _deployment_identity(deployment_after) != _deployment_identity(deployment_before):
            raise PlanError("deployment session or service processes changed during measurement")
    except (OSError, ValueError) as exc:
        return None, failed(f"模型测量后检查失败，读数作废：{exc}", ERROR_ENVIRONMENT)

    produced = _new_run_dir(work_dir, before)
    if produced is None:
        return None, failed(
            f"{mode} 模式执行返回成功，但 {work_dir} 下未出现新的结果目录"
            "——先核对 aisbench.log 与 work-dir 参数是否指到同一处，再重跑",
            ERROR_CONTRACT,
        )
    # Preserve each measurement's full graph evidence alongside its raw output.
    # The common work directory is reused by later repeats.
    for name in ("deployment-before.json", "deployment-after.json"):
        receipt = work_dir / name
        if receipt.is_file():
            (produced / name).write_bytes(receipt.read_bytes())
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
                "model_deployment": _deployment_identity(_measurement_receipt(produced)),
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
        # repeat/采样数落进 metrics：进度面（state.json 的 outputs）据它们写
        # 「golden 第 N 轮 · 采样 X 条」——量到了不写，读方就只能写个光秃秃
        # 的 "golden"。采样数是文件里的条数（.jsonl 数非空行），不是文件数：
        # 一轮全部预测落在一个文件里，文件数永远是 1。
        metrics={
            "repeat": repeat,
            "prediction_files": len(predictions),
            "prediction_samples": _count_samples(predictions),
        },
    )


def _count_samples(paths: list[Path]) -> int:
    """预测文件里的样本条数（.jsonl 数非空行；.json 数组取长度）。

    数不出就少数——这是展示面的数，不拦执行。
    """
    total = 0
    for path in paths:
        try:
            if path.suffix == ".jsonl":
                with path.open(encoding="utf-8", errors="replace") as handle:
                    total += sum(1 for line in handle if line.strip())
            else:
                data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
                total += len(data) if isinstance(data, list) else 1
        except (OSError, ValueError):
            continue
    return total


def perf(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """以 perf 模式跑一轮性能测试并归一化结果。

    入：``context.task.params`` 支持 ``scope``、``repeat``（本轮序号，决定产物文件
    名）与各项基准参数。
    出：成功时产物为 ``<范围>/e2e/perf/r{序号}.json``，指标含该轮吞吐；归一化结果
    缺少吞吐字段时判失败——没有吞吐的性能产物无法参与中位数计算。

    轮件随测随盖 ``serving_session`` 戳（服务租约的 ``pid``＋``started_at``，刀②
    (c)）：汇总面据它检测「测量中途换过服务」的会话混杂，判定面据它区分同窗配对
    与跨窗解读。租约不在或形态不全时写 null——量不到不冒充。
    """
    params: dict[str, Any] = context.task.params
    base = scope_dir(deps.run_dir, params)
    work_dir = base / "e2e" / "perf" / "raw"

    # 在压测前取负载快照：压测自身会抬高负载，事后取到的是被自己影响后的值
    load_snapshot = host_load()
    # 服务会话戳与负载快照同期取（刀② (c)）：它是「这份读数由哪一次服务启动产出」
    # 的身份——同一范围的轮出现两种戳＝测量中途换过服务＝读数被会话混杂污染
    session = _serving_session(deps)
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
    if isinstance(normalized, dict):
        # 会话戳始终落键（量不到写 null）：形态稳定优先——「没量到」与「没这回事」
        # 在下游是两种语义，缺键会被当成后者
        deployment = _measurement_receipt(produced)
        normalized["serving_session"] = {"deployment_session_id": deployment["session_id"]} if deployment else session
        if deployment:
            normalized["model_deployment"] = _deployment_identity(deployment)
        if load_snapshot is not None:
            normalized["controller_load" if deployment else "host_load"] = load_snapshot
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
    # 此拦住。门槛＝任务参数 > ``resolved.bench.min_stable_samples``（配置面）>
    # 内置 10；0 表示不检查（小模型/短请求的稳态窗天然很窄时，由部署方显式放宽）。
    configured_floor = params.get("min_stable_samples")
    if configured_floor is None:
        resolved_cfg = params.get("resolved") or _load_resolved(deps) or {}
        bench_cfg = (
            resolved_cfg.get("bench") if isinstance(resolved_cfg, dict) else None
        )
        if isinstance(bench_cfg, dict) and bench_cfg.get("min_stable_samples") is not None:
            configured_floor = bench_cfg.get("min_stable_samples")
    try:
        floor = MIN_STABLE_SAMPLES if configured_floor is None else int(configured_floor)
    except (TypeError, ValueError):
        floor = MIN_STABLE_SAMPLES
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
            "controller_load" if _measurement_receipt(work_dir) else "host_load": load_snapshot,
        },
        evidence=[{"path": rel, "fields": [THROUGHPUT_KEY, "stable_sample_count"]}],
    )


def aggregate(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """汇总同一范围的多轮性能结果（稳健统计，刀② 关联项 1(b)/(c)/(f)）。

    入：``context.task.params`` 支持 ``scope`` 与 ``min_rounds``（最少轮件数，
    默认 3，在弃 warmup 之前按**轮件数**把关）。
    出：成功时产物为 ``<范围>/e2e/perf_summary.json``，含吞吐中位数、各轮吞吐、
    极差离散度（旧口径，兼容保留）、稳健噪声带与延迟中位聚合；轮次不足或存在缺
    吞吐的轮次时判失败。

    统计面三件事：

    - **弃 warmup 首轮**：轮件 >=4 时 ``r1`` 不入统计（服务启动后的首轮带冷加载
      偏置），弃轮与吞吐随 ``warmup_dropped`` 落档；少于 4 轮（旧 run／复测追加
      形态）全量入统计并注记。弃的是 r1 本尊——复测追加形态（r1 已退役、目录从
      r4 起）没有「首轮」可言，不弃任何轮。
    - **IQR/MAD 定带**：``noise_band_pct`` 取 ``iqr_pct`` 与归一化 ``mad_pct`` 的
      宽者。小 N 下两者各有失效方向：MAD 可退化为 0（多数轮同值＋一个离群轮），
      IQR 被离群轮抬宽——取宽者＝朝保守侧失效。判定面 (d) 的 keep 门读它：带内
      增益判不了收益，宁可多回退一个候选，不可把噪声当收益保留。
    - **离群轮注记**：1.5×IQR 栅外的轮记进 ``outlier_rounds``——中位数本身稳健，
      不删该轮，但判读面必须看得见它（skill 线「离群轮处置记录」同位面）。

    会话面 (c)：各轮 ``serving_session`` 戳聚成 ``serving_sessions``；同范围出现
    两种戳＝``restart_detected``（测量中途换过服务，中位数混了两次启动的读数）。
    戳不全（旧代码产物）时为 null——量不到不判。延迟面 (f)：``median_ttft_ms``/
    ``median_tpot_ms``/``median_itl_ms`` 跨轮取中位进 ``latency``；键缺席记 null
    ＋ ``ttft_gate_note``（延迟锚不可用的降级理由）。三注记位（离群处置/布局
    口径桥/延迟锚降级）常驻键、无事写 null，终报按「无注记」占位。
    """
    params: dict[str, Any] = context.task.params
    base = scope_dir(deps.run_dir, params)
    perf_dir = base / "e2e" / "perf"
    min_rounds = int(params.get("min_rounds", 3))

    try:
        rounds = _load_rounds(perf_dir)
    except _ContractError as exc:
        # 指引统一在拒绝边界给一次（raise 侧只述事实）——文案对齐 operator.py
        # 同型 str(exc) 追加式
        return failed(str(exc) + "——按报错处置该轮后重提本汇总", ERROR_CONTRACT)
    if len(rounds) < min_rounds:
        return failed(
            f"{perf_dir} 下仅 {len(rounds)} 轮结果，少于要求的 {min_rounds} 轮"
            f"——先跑满 {min_rounds} 轮 perf 再重提本汇总",
            ERROR_CONTRACT,
        )

    # 弃 warmup 首轮（仅当 r1 在场且弃后仍有足量轮）
    warmup = None
    kept = rounds
    if rounds[0]["round"] == 1 and len(rounds) >= WARMUP_DROP_MIN_ROUNDS:
        warmup = rounds[0]
        kept = rounds[1:]

    throughputs = [item["throughput"] for item in kept]
    round_loads = [item["load"] for item in kept if item["load"] is not None]

    center = median(throughputs)
    spread_pct = (
        (max(throughputs) - min(throughputs)) / center * 100.0 if center else 0.0
    )

    band, iqr_pct, mad_pct, outlier_rounds = _robust_band(kept, center)

    latency, latency_missing = _latency_summary(kept)
    sessions, stamps_missing = _session_summary(kept)
    if stamps_missing or not sessions:
        restart_detected = None
    else:
        restart_detected = len(sessions) > 1

    notes = _summary_notes(
        kept, warmup, outlier_rounds, restart_detected, latency_missing
    )

    warmup_record = None
    if warmup is not None:
        warmup_record = {
            "round": warmup["round"],
            "throughput": warmup["throughput"],
            "source": warmup["path"].relative_to(deps.run_dir).as_posix(),
        }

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
                # 稳健噪声带：判定面 (d) 的 keep 门读它。None＝轮件不足两只或
                # 中位非正，带量不出（判定面退回旧口径，不拿猜的带拦人）
                "noise_band_pct": band,
                "iqr_pct": iqr_pct,
                "mad_pct": mad_pct,
                "warmup_dropped": warmup_record,
                "outlier_rounds": outlier_rounds,
                "latency": latency,
                "serving_sessions": sessions,
                "restart_detected": restart_detected,
                "perf_outlier_note": notes["perf_outlier_note"],
                "json_layout_bridge": notes["json_layout_bridge"],
                "ttft_gate_note": notes["ttft_gate_note"],
                # 各轮的整机负载。离散度偏大时，它是判断"是否环境所致"的第一手
                # 依据——同一口径在负载悬殊的时段测出的吞吐本不可直接相比。
                "host_loadavg_rounds": round_loads or None,
                "sources": [
                    item["path"].relative_to(deps.run_dir).as_posix() for item in kept
                ],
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
            "noise_band_pct": band,
            "restart_detected": restart_detected,
            "host_loadavg_rounds": round_loads or None,
        },
        evidence=[
            {
                "path": rel,
                "fields": [
                    "throughput_median",
                    "throughput_rounds",
                    "noise_band_pct",
                    "restart_detected",
                ],
            }
        ],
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


# ---------------------------------------------------------------- 统计内件


class _ContractError(Exception):
    """轮件不满足聚合契约（不可读/缺吞吐）——转 ERROR_CONTRACT 任务失败。"""


def _load_rounds(perf_dir: Path) -> list[dict[str, Any]]:
    """入：``perf_dir`` 单轮件目录。出：按轮号升序的轮记录列表。

    只认 ``r{数字}.json`` 且**按数值排**：旧实现的 ``sorted(glob)`` 是字典序，
    ``r10`` 会排在 ``r2`` 前（轮号过十时中位数取错轮）；杂名件（非轮产物）也
    不该混进统计。轮记录带吞吐、负载与原始件引用；任一轮缺数值型吞吐即抛
    ``_ContractError``，由调用方转任务失败。
    """
    entries: list[tuple[int, Path]] = []
    if perf_dir.is_dir():
        for path in perf_dir.glob("*.json"):
            match = re.fullmatch(r"r(\d+)\.json", path.name)
            if match:
                entries.append((int(match.group(1)), path))
    entries.sort()

    rounds: list[dict[str, Any]] = []
    for number, path in entries:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise _ContractError(f"{path.name} 不可读：{exc}") from exc
        value = data.get(THROUGHPUT_KEY) if isinstance(data, dict) else None
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise _ContractError(f"{path.name} 缺少数值型 {THROUGHPUT_KEY}")
        load = data.get("host_load") if isinstance(data, dict) else None
        loadavg = (
            float(load["loadavg_1m"])
            if isinstance(load, dict) and load.get("loadavg_1m") is not None
            else None
        )
        rounds.append(
            {
                "round": number,
                "path": path,
                "data": data if isinstance(data, dict) else {},
                "throughput": float(value),
                "load": loadavg,
            }
        )
    return rounds


def _robust_band(
    kept: list[dict[str, Any]], center: float
) -> tuple[float | None, float | None, float | None, list[dict[str, Any]]]:
    """入：``kept`` 入统计的轮记录、``center`` 吞吐中位数。
    出：``(noise_band_pct, iqr_pct, mad_pct, outlier_rounds)``。

    IQR 与归一化 MAD 的宽者为带（保守侧失效，见 aggregate 文档）；1.5×IQR 栅外
    的轮记为离群轮（注记不删除）。轮数不足两只或中位非正时三值为 None——带
    量不出，不硬算。
    """
    values = [item["throughput"] for item in kept]
    if len(values) < 2 or center <= 0:
        return None, None, None, []
    quartiles = statistics.quantiles(values, n=4, method="inclusive")
    q1, q3 = quartiles[0], quartiles[2]
    iqr = q3 - q1
    iqr_pct = iqr / center * 100.0
    deviations = sorted(abs(v - center) for v in values)
    mad = median(deviations)
    mad_pct = MAD_SCALE * mad / center * 100.0
    band = round(max(iqr_pct, mad_pct), 2)
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outliers = [
        {"round": item["round"], "throughput": item["throughput"]}
        for item in kept
        if item["throughput"] < lo or item["throughput"] > hi
    ]
    return band, round(iqr_pct, 2), round(mad_pct, 2), outliers


def _latency_summary(
    kept: list[dict[str, Any]],
) -> tuple[dict[str, Any], int]:
    """入：``kept`` 入统计的轮记录。出：``(latency 块, 延迟键不全的轮数)``。

    各延迟指标在**有该键的轮**上取中位（缺键轮不顶 0 进中位）；全部轮缺键时该
    指标记 null。延迟键不全（三键有缺）的轮数供 ``ttft_gate_note`` 报降级理由
    ——部分缺键同样是降级：该轮对缺的指标没有发言权。
    """
    latency: dict[str, Any] = {}
    for label, key in _LATENCY_KEYS:
        values = [
            float(item["data"][key])
            for item in kept
            if isinstance(item["data"].get(key), (int, float))
            and not isinstance(item["data"].get(key), bool)
        ]
        latency[f"{label}_median_ms"] = (
            round(median(values), 2) if values else None
        )
    missing = sum(1 for item in kept if not _latency_complete(item["data"]))
    return latency, missing


def _latency_complete(data: dict[str, Any]) -> bool:
    """出：该轮件的三个延迟中位键是否齐备且数值型。"""
    return all(
        isinstance(data.get(key), (int, float)) and not isinstance(data.get(key), bool)
        for _, key in _LATENCY_KEYS
    )


def _session_summary(
    kept: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], bool]:
    """入：``kept`` 入统计的轮记录。出：``(去重会话列表, 戳缺失标志)``。

    多目标会话身份为 ``deployment_session_id``，旧单机会话为
    ``(pid, started_at)`` 二元组；任一轮
    无戳（或戳形态不全）即 ``stamps_missing``——此时重启检测量不到，由调用方
    记 null。列表按身份排序，确定性落档。
    """
    idents: dict[str, dict] = {}
    stamps_missing = False
    for item in kept:
        stamp = item["data"].get("serving_session")
        if isinstance(stamp, dict):
            if isinstance(stamp.get("deployment_session_id"), str) and stamp["deployment_session_id"]:
                ident = {"deployment_session_id": stamp["deployment_session_id"]}
            elif stamp.get("pid") is not None and stamp.get("started_at") is not None:
                ident = {"pid": stamp["pid"], "started_at": stamp["started_at"]}
            else:
                ident = None
            if ident is None:
                stamps_missing = True
            else:
                idents[json.dumps(ident, sort_keys=True)] = ident
        else:
            stamps_missing = True
    # 排序键走字符串化：手写轮件的 pid/started_at 类型不受控，裸元组排序会在
    # int/str 混型上抛 TypeError
    sessions = sorted(idents.values(), key=lambda v: (str(v.get("deployment_session_id", v.get("started_at", ""))), str(v.get("pid", ""))))
    return sessions, stamps_missing


def _summary_notes(
    kept: list[dict[str, Any]],
    warmup: dict[str, Any] | None,
    outlier_rounds: list[dict[str, Any]],
    restart_detected: bool | None,
    latency_missing: int,
) -> dict[str, str | None]:
    """入：聚合面已算出的各事实。出：三个判读注记位（无事为 None）。

    - ``perf_outlier_note``：离群轮与 warmup 弃轮的处置记录（判读面要看「统计里
      哪些轮被特殊处置过」）。
    - ``json_layout_bridge``：轮件布局异质（同一批混有新旧形态产物——换码续测形
      态），缺哪面点名哪面；全同构时为 None。
    - ``ttft_gate_note``：延迟锚不可用的降级理由（有轮缺 ``median_*_ms`` 键）。
    """
    parts: list[str] = []
    if warmup is not None:
        parts.append(
            f"r{warmup['round']} 弃为 warmup 首轮"
            f"（吞吐 {warmup['throughput']:g}，不入统计）"
        )
    elif len(kept) < WARMUP_DROP_MIN_ROUNDS:
        parts.append(
            f"轮次不足（{len(kept)}<{WARMUP_DROP_MIN_ROUNDS}）未弃 warmup 首轮"
        )
    for item in outlier_rounds:
        parts.append(
            f"r{item['round']} 吞吐 {item['throughput']:g} 在 1.5×IQR 栅外"
            "（离群轮，入中位数但已注记）"
        )
    perf_outlier_note = "；".join(parts) or None

    # 布局异质：任一面（负载戳/延迟键/会话戳）在同批轮间「有/无」不齐
    layout_missing: dict[str, list[int]] = {}
    for face, probe in (
        ("host_load", lambda data: isinstance(data.get("host_load"), dict)),
        ("median_*_ms 延迟键", _latency_complete),
        (
            "serving_session 戳",
            lambda data: isinstance(data.get("serving_session"), dict),
        ),
    ):
        absent = [item["round"] for item in kept if not probe(item["data"])]
        if absent and len(absent) < len(kept):  # 部分缺＝异质；全缺＝同构缺
            layout_missing[face] = absent
    if layout_missing:
        detail = "、".join(
            f"r{','.join(str(r) for r in rounds_of)}缺{face}"
            for face, rounds_of in layout_missing.items()
        )
        json_layout_bridge = (
            f"轮件布局异质（{detail}）——同批混有新旧形态产物"
            "（换码续测形态），缺面按降级聚合"
        )
    else:
        json_layout_bridge = None

    if latency_missing:
        ttft_gate_note = (
            f"{latency_missing}/{len(kept)} 轮延迟键不全"
            "（median_ttft_ms/median_tpot_ms/median_itl_ms 有缺）——缺键轮"
            "不进该指标中位，延迟锚按降级聚合"
        )
    else:
        ttft_gate_note = None

    return {
        "perf_outlier_note": perf_outlier_note,
        "json_layout_bridge": json_layout_bridge,
        "ttft_gate_note": ttft_gate_note,
    }


def _serving_session(deps: ExecutorDeps) -> dict[str, Any] | None:
    """入：``deps`` 共用依赖。出：度量时刻的服务会话身份；量不到为 None。

    会话身份取 ``baseline/service_lease.json`` 的 ``pid``＋``started_at``——
    服务（重）启动会重写这份登记，两项合起来唯一指认「哪一次启动」。同窗配对
    （(c)）的会话方差扣除与重启污染检测都靠它。取不到或形态不全（缺任一项）
    返回 None：残缺戳冒充身份会让两次启动被认成同窗。
    """
    lease_path = deps.run_dir / "baseline" / "service_lease.json"
    try:
        data = json.loads(lease_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    if data.get("deployment") and data.get("session_id"):
        return {"deployment_session_id": data["session_id"]}
    pid = data.get("pid")
    started = data.get("started_at")
    if (
        isinstance(pid, int)
        and not isinstance(pid, bool)
        and isinstance(started, str)
        and started
    ):
        return {"pid": pid, "started_at": started}
    return None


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
