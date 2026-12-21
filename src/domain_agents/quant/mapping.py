"""quant 域代理的收口脚本：brief → 流的输入、流产物 → 交卷件。

**为什么是脚本**：字段搬运与读数汇总是确定性的，不该交给 LLM 每次转述。子 agent
只负责按量化流跑，两头的搬运由本模块做——同一份 brief 恒得同一份 `goal.json`，
同一批流产物恒得同一份 `result.json`，可断言、可回归，也没有「手填数字」的口子。

**用法**（子 agent 在它的 shell 里调，tuner 侧不感知）：

```bash
# 阶段 1：brief → work/goal.json（流量化的 GOAL 输入）
python -m domain_agents.quant.mapping goal --brief <handoff_brief.json>

# 阶段 2：停服务 → 写 work/release.json → 收口交卷
#   --round N：指定本流要提交的轮（调优常提交中间最优轮，不能自动取最大轮）；
#              漏传退回 work/round_* 里的最大轮，并把实际采用的那份账本写进 evidence_refs。
#   --manifest：直接指定轮账本路径（救火/复算），优先于 --round。
python -m domain_agents.quant.mapping result --brief <handoff_brief.json> --round <N>
```

`result` 子命令按接入指南的顺序办事：

1. 核对 `work/release.json`（正结果必须先释放资源，见 ``release.py``）；
2. 从流产物汇总读数：`work/round_<N>/quant_manifest.json` 指明的交付轮、该轮
   `eval_result.json`、`fp_baseline.json`——**不读任何手写数字**；
3. 校验提案 → 原子写提案 → 校验 result → 原子写 result。

契约自检调 tuner 的 ``validate_domain_proposal`` 与 ``verify_domain_result``；
tuner 不在 import 面时只告警跳过（离线开发用），上机必在。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

from domain_agents.common.model_service.accuracy_profile import resolve_accuracy_profile
from domain_agents.common.model_service.trust_remote import resolve_trust_remote_code
from domain_agents.quant import release, round_usage

__all__ = ["brief_to_goal", "work_to_result", "main"]

AGENT_NAME = "quant-agent"

# 到点前留的收尾时间（指南：留 120s 收尾并 flush result）。
TAIL_RESERVE_S = 120
# 流内一条候选的默认精度容差（百分点）——brief 没给显式容差时用于逐轮判读。
DEFAULT_MAX_LOSS_PP = 1.0
# 派单未点名数据集时的唯一缺省。
_DEFAULT_ACCURACY = {"id": "gpqa", "task": "gpqa_gen_0_shot_str", "scope": "full"}
# 量化评测只派精度。未点名时为 acc；点了 perf 或其他值则拒绝。
_EVAL_MODES = frozenset({"acc"})

_ROUND_RE = re.compile(r"round_(\d+)")


class MappingError(Exception):
    """映射输入不齐——fail-closed（不猜、不补缺键）。"""


# ───────────────────────────────────────────────────────────── 小工具


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_optional(path: Path) -> dict[str, Any]:
    """出：可有可无的 JSON 对象；缺席/坏件＝空字典（不拦交卷）。"""
    if not path.is_file():
        return {}
    try:
        payload = _load(path)
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _write_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.partial-{os.getpid()}")
    _write(partial, payload)
    os.replace(partial, path)


def _need(mapping: Any, *keys: str) -> Any:
    """按路径取必填值（点分）；缺＝MappingError，不猜默认。"""
    value: Any = mapping
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            raise MappingError(f"brief 缺 {'.'.join(keys)}")
        value = value[key]
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _iso(epoch: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(epoch))


def _number(value: Any) -> float | None:
    """出：有限数值；布尔、字符串、NaN 一律 None。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return number


def _resolve(workspace: Path, raw: Any, default: Path | None) -> Path | None:
    """出：把 manifest 里的相对路径按工作区解析成绝对路径。"""
    if raw is None or str(raw).strip() == "":
        return default
    path = Path(str(raw))
    return path if path.is_absolute() else Path(workspace) / path


def _cards(brief: dict[str, Any]) -> list[int]:
    for holder in (brief.get("resource_grant"), (brief.get("identity") or {}).get("hardware")):
        nodes = holder.get("nodes") if isinstance(holder, dict) else None
        if isinstance(nodes, list) and nodes and isinstance(nodes[0], dict):
            raw = nodes[0].get("cards")
            if isinstance(raw, list):
                got = [int(c) for c in raw if isinstance(c, (int, str)) and str(c).isdigit()]
                if got:
                    return got
    return []


def _budget_seconds(brief: dict[str, Any]) -> int | None:
    """仅映射显式 run 业务预算，忽略已退役的域租约环境变量。"""
    candidates: list[float] = []
    remaining = _number(((brief.get("process") or {}).get("time_budget") or {}).get("remaining_disposable_s"))
    if remaining is not None and remaining > 0:
        candidates.append(remaining)
    if not candidates:
        return None
    budget = int(min(candidates))
    if budget <= TAIL_RESERVE_S:
        return max(1, budget)
    return budget - TAIL_RESERVE_S


# ─────────────────────────────────────────── 输入映射：brief → GOAL


def _eval_modes(brief: dict[str, Any]) -> list[str]:
    """出：本轮要派的评测模式。只认精度 ``acc``。

    brief 未给 ``eval_mode`` 时为 ``["acc"]``。点了名则必须是 ``acc``，
    或只含 ``acc`` 的列表。``perf`` 与其他值拒绝，不改回缺省。
    """
    named = brief.get("eval_mode", None)
    if named is None:
        return ["acc"]
    if isinstance(named, str):
        named = [named]
    if not isinstance(named, list) or not named:
        raise MappingError("eval_mode 只认 acc，或只含 acc 的非空列表")
    modes: list[str] = []
    for index, item in enumerate(named):
        if item not in _EVAL_MODES:
            raise MappingError(f"eval_mode[{index}] 只认 acc，实际为 {item!r}")
        if item in modes:
            raise MappingError(f"eval_mode 重复：{item}")
        modes.append(item)
    return modes


def _accuracy_datasets(brief: dict[str, Any], default_api_mode: str | None = None) -> list[dict[str, str]]:
    """出：精度工单要带的数据集。未点名时只有缺省那一条。

    brief 的 ``accuracy_datasets`` 是 ``{id, task, scope?}`` 列表。``id`` 与 ``task``
    原样进入工单，不对照任何任务表。点了名却缺字段则拒绝，不改回缺省。
    """
    named = brief.get("accuracy_datasets", None)
    if named is None:
        entry = dict(_DEFAULT_ACCURACY)
        if default_api_mode in ("chat", "completion"):
            entry["api_mode"] = default_api_mode
        return [entry]
    if not isinstance(named, list) or not named:
        raise MappingError("accuracy_datasets 应为非空列表（每项含 id 与 task）")
    seen: set[str] = set()
    datasets: list[dict[str, str]] = []
    for index, item in enumerate(named):
        where = f"accuracy_datasets[{index}]"
        if not isinstance(item, dict):
            raise MappingError(f"{where} 应为对象")
        dataset_id = item.get("id")
        task = item.get("task")
        if not isinstance(dataset_id, str) or not dataset_id.strip():
            raise MappingError(f"{where}.id 应为非空字符串")
        if not isinstance(task, str) or not task.strip():
            raise MappingError(f"{where}.task 应为非空字符串")
        if dataset_id in seen:
            raise MappingError(f"{where}.id 重复：{dataset_id}")
        seen.add(dataset_id)
        scope = item.get("scope", "full")
        if not isinstance(scope, str) or not scope.strip():
            raise MappingError(f"{where}.scope 应为非空字符串")
        entry = {"id": dataset_id, "task": task, "scope": scope}
        api_mode = item.get("api_mode")
        if isinstance(api_mode, str) and api_mode.strip():
            entry["api_mode"] = api_mode.strip()
        datasets.append(entry)
    return datasets


def brief_to_goal(brief: dict[str, Any], workspace: Path) -> dict[str, Any]:
    """brief(v1.4) → 流量化 GOAL 输入。字段名沿用 flow 的 goal.json。"""
    model_path = Path(str(_need(brief, "identity", "model", "path")))
    if not model_path.exists():
        raise MappingError(f"identity.model.path 不存在：{model_path}")
    # model_type 是模型身份（HuggingFace 官方模型名），不是 config.json 的架构名：
    # 用户/tuner 给了名字就用它；否则取 config._name_or_path 的末段；再不行才退回 config.model_type。
    cfg: dict[str, Any] = {}
    try:
        cfg = _load(model_path / "config.json")
    except (OSError, ValueError) as exc:
        raise MappingError(f"读不出模型 config.json：{exc}") from exc
    name = ((brief.get("identity") or {}).get("model") or {}).get("name")
    or_path = cfg.get("_name_or_path")
    model_type = (
        (name if isinstance(name, str) and name.strip() else None)
        or (Path(str(or_path)).name if isinstance(or_path, str) and or_path.strip() else None)
        or (cfg.get("model_type") if isinstance(cfg.get("model_type"), str) and cfg.get("model_type") else None)
    )
    if not model_type:
        raise MappingError(
            "拿不到模型名（identity.model.name / config._name_or_path / config.model_type 都为空）——不猜"
        )

    # 未点名时缺省一条；点了名则 id/task 原样进入工单，不在这里登记任务表。
    profile = resolve_accuracy_profile(
        "auto", "auto", model_path=str(model_path), tokenizer_path=str(model_path))
    default_api_mode = (profile["accuracy_api_mode"]
                        if profile.get("chat_template_available") is not None else None)
    datasets = _accuracy_datasets(brief, default_api_mode)
    launch = (brief.get("baseline_reference") or {}).get("launch") or {}
    launch_argv = launch.get("argv") if isinstance(launch, dict) else None
    trust_remote_code = resolve_trust_remote_code(
        brief.get("trust_remote_code", "auto"),
        model_path=str(model_path),
        serve_command=launch_argv,
    )["trust_remote_code"]
    constraints = (brief.get("objective") or {}).get("constraints") or {}

    goal = {
        "model_path": str(model_path),
        "model_name": _need(brief, "identity", "model", "name"),
        "model_type": model_type,
        "dataset": datasets[0]["id"],
        "eval_modes": _eval_modes(brief),
        "accuracy_datasets": datasets,
        "trust_remote_code": trust_remote_code,
        # 精度门槛：brief 没给显式容差时用 1.0pp，并把来源写清楚（不冒充用户口径）
        "accuracy_requirement": {
            "mode": "relative" if constraints.get("golden_pass_required") else "none",
            "max_loss_pct": DEFAULT_MAX_LOSS_PP,
            "source": "default_1pp",
            "per_dataset": {item["id"]: DEFAULT_MAX_LOSS_PP for item in datasets},
        },
        "golden_pass_required": bool(constraints.get("golden_pass_required")),
        "device_type": "npu",
        "device_indices": _cards(brief),
        "save_path": "round_1/quantized",
        "timeout_sec": _budget_seconds(brief),
        "brief_id": _need(brief, "brief_id"),
        "run_id": _need(brief, "run_id"),
    }
    return goal


# ─────────────────────────────────────── 流产物 → 读数 / 候选 / 交卷


def _flow_rounds(workspace: Path) -> list[dict[str, Any]]:
    """出：流写下的各轮目录（`work/round_<N>/`，带该轮 eval_result）。"""
    rounds: list[dict[str, Any]] = []
    work = Path(workspace) / "work"
    if not work.is_dir():
        return rounds
    for directory in work.glob("round_*"):
        match = _ROUND_RE.fullmatch(directory.name)
        if match is None or not directory.is_dir():
            continue
        rounds.append(
            {
                "round": int(match.group(1)),
                "dir": directory,
                "eval": _load_optional(directory / "eval_result.json"),
            }
        )
    rounds.sort(key=lambda item: int(item["round"]))
    return rounds


def _final_round(manifest: dict[str, Any], rounds: list[dict[str, Any]]) -> int | None:
    """出：manifest 指向的那一轮；manifest 没写就取流里最后一轮。"""
    match = _ROUND_RE.search(str(manifest.get("quantized_path") or ""))
    if match is not None:
        return int(match.group(1))
    return int(rounds[-1]["round"]) if rounds else None


def _dataset_scores(group: Any) -> dict[str, float]:
    """出：`{数据集: 分数}`——只收数值分数，坏条目跳过。"""
    if not isinstance(group, dict):
        return {}
    scores: dict[str, float] = {}
    for name, item in group.items():
        if not isinstance(item, dict):
            continue
        score = _number(item.get("score"))
        if score is not None:
            scores[str(name)] = score
    return scores


def _fp_baseline(workspace: Path, rounds: list[dict[str, Any]]) -> dict[str, Any]:
    """出：FP 基线件（顶层优先，其次各轮目录里的那份）。"""
    candidates = [Path(workspace) / "work" / "fp_baseline.json"]
    candidates.extend(item["dir"] / "fp_baseline.json" for item in rounds)
    for path in candidates:
        payload = _load_optional(path)
        if _dataset_scores(payload.get("datasets")):
            return payload
    return {}


def _observed(
    rounds: list[dict[str, Any]],
    final_round: int | None,
    baseline: dict[str, Any],
) -> dict[str, Any] | None:
    """出：最终一轮的精度读数（候选分 + FP 基线 + 损失 pp）；没有读数＝None。"""
    if final_round is None:
        return None
    entry = next((item for item in rounds if item["round"] == final_round), None)
    candidate_scores = _dataset_scores(((entry or {}).get("eval") or {}).get("datasets"))
    if not candidate_scores:
        return None
    baseline_scores = _dataset_scores(baseline.get("datasets"))
    datasets: dict[str, Any] = {}
    for name, score in candidate_scores.items():
        item: dict[str, Any] = {"score": score}
        if name in baseline_scores:
            item["baseline_score"] = baseline_scores[name]
            item["loss_pp"] = round(baseline_scores[name] - score, 2)
        datasets[name] = item
    return {
        "round": final_round,
        "eval_result": f"round_{final_round}/eval_result.json",
        "datasets": datasets,
    }


def _iteration_rounds(
    rounds: list[dict[str, Any]],
    final_round: int | None,
    baseline: dict[str, Any],
) -> list[dict[str, Any]]:
    """出：iteration_log 的 rounds——逐轮从流产物生成，不手写。"""
    baseline_scores = _dataset_scores(baseline.get("datasets"))
    items: list[dict[str, Any]] = []
    for entry in rounds:
        evaluation = entry.get("eval") or {}
        item: dict[str, Any] = {
            "round": entry["round"],
            "title": f"量化第 {entry['round']} 轮",
            "measured_ok": bool(evaluation) and evaluation.get("state_failure") is None,
            "kept_internally": entry["round"] == final_round,
            "validation": f"round_{entry['round']}/eval_result.json",
        }
        scores = _dataset_scores(evaluation.get("datasets"))
        if scores and all(name in baseline_scores for name in scores):
            item["precision_pass"] = all(
                baseline_scores[name] - score <= DEFAULT_MAX_LOSS_PP for name, score in scores.items()
            )
        items.append(item)
    if items:
        return items
    return [
        {
            "round": 1,
            "title": "量化调优流（单轮）",
            "measured_ok": False,
            "kept_internally": False,
            "validation": _round_manifest_ref(final_round),
        }
    ]


def _work_path(work: Path, raw: Any, default: Path | None) -> Path | None:
    """出：账本里的路径按 work 解析——写端 ``rel_or_abs`` 的基准是 work，不是 workspace。"""
    if raw is None or str(raw).strip() == "":
        return default
    path = Path(str(raw))
    return path if path.is_absolute() else work / path


def _round_dirs(work: Path) -> list[tuple[int, Path]]:
    """出：``work/round_<N>/`` 目录，按轮号升序。"""
    rounds: list[tuple[int, Path]] = []
    if not work.is_dir():
        return rounds
    for directory in work.glob("round_*"):
        match = _ROUND_RE.fullmatch(directory.name)
        if match is None or not directory.is_dir():
            continue
        rounds.append((int(match.group(1)), directory))
    return sorted(rounds)


def _round_manifest(work: Path, round_no: int | None, manifest_path: str | None) -> tuple[dict[str, Any], int | None]:
    """出：要交付那一轮的轮账本与轮号。

    写端每轮写 ``work/round_<N>/quant_manifest.json``；域内没有“顶层总指针”这种
    产物（早期读端读 ``work/quant_manifest.json`` 属于实现失误，已删）。轮号来源
    优先级：``--manifest`` 显式账本 > ``--round`` 显式轮号 > ``work/round_*`` 最大轮兜底。
    """
    if manifest_path:
        path = Path(manifest_path)
        if not path.is_file():
            raise MappingError(f"指定的轮账本不存在：{path}")
        return _load(path), round_no
    if round_no is None:
        rounds = _round_dirs(work)
        round_no = rounds[-1][0] if rounds else None
    if round_no is None:
        return {}, None
    path = work / f"round_{round_no}" / "quant_manifest.json"
    if not path.is_file():
        return {}, round_no
    try:
        return _load(path), round_no
    except (OSError, ValueError) as exc:
        raise MappingError(f"轮账本读不出：{path}（{exc}）") from exc


def _round_manifest_ref(round_no: int | None) -> str:
    """出：轮账本在 workspace 内的相对引用（提案与 iteration_log 引用用）。"""
    if round_no is None:
        return "work/round_<N>/quant_manifest.json"
    return f"work/round_{round_no}/quant_manifest.json"


def _collect_candidate(
    workspace: Path, round_no: int | None = None, manifest_path: str | None = None
) -> dict[str, Any]:
    """出：要交付那一轮的量化权重与配置（只认轮账本，不猜顶层指针）。

    账本键 ``quantized_path``（权重目录）、``quant_config_path``（配置）、
    ``exit_code``；键缺失时退回 ``work/quantized`` 与 ``work/quant_config.yaml``。
    相对路径一律按 ``work`` 解析，与写端 ``rel_or_abs`` 的基准一致。
    """
    work = Path(workspace) / "work"
    manifest, round_no = _round_manifest(work, round_no, manifest_path)
    quantized = _work_path(work, manifest.get("quantized_path"), work / "quantized")
    quant_config = _work_path(work, manifest.get("quant_config_path"), work / "quant_config.yaml")
    return {
        "manifest": manifest,
        "round": round_no,
        "quantized": quantized,
        "quant_config": quant_config,
        "ok": bool(
            quantized is not None and quantized.is_dir() and quant_config is not None and quant_config.is_file()
        ),
        "exit_code": manifest.get("exit_code"),
    }


def _build_proposal(
    candidate: dict[str, Any],
    brief: dict[str, Any],
    observed: dict[str, Any] | None,
) -> dict[str, Any]:
    """出：恰一支 ``config_snapshot`` 提案（完整生效面）。"""
    baseline = brief.get("baseline_reference") or {}
    effective = baseline.get("effective_config") or {}
    rationale = (
        "量化候选由量化调优流产出；生效面＝量化权重路径（QUANT_MODEL_PATH）＋量化配置，基线的 serving_flags 整份继承。"
    )
    if observed is not None:
        rationale += (
            f" 精度读数取自流第 {observed['round']} 轮 eval_result"
            "（数据集分数与 FP 基线对照见 internal_validation.observed）。"
        )
    evidence_refs = [
        "brief.identity.model",
        "brief.baseline_reference",
        _round_manifest_ref(candidate["round"]),
    ]
    if observed is not None:
        evidence_refs.append(observed["eval_result"])
    return {
        "id": "quant-w8a8",
        "priority": 1,
        "title": "量化候选（W8A8）",
        "kind": "config_snapshot",
        "change": {
            "serving_flags": dict(effective.get("serving_flags") or {}),
            "env": {"QUANT_MODEL_PATH": str(candidate["quantized"])},
            "files": [{"path": str(candidate["quant_config"]), "sha256": _sha256(candidate["quant_config"])}],
        },
        "rationale": rationale,
        "evidence_refs": evidence_refs,
        "expected_effect": {
            "metric": "throughput_qps",
            "delta_pct": 0.0,
            "confidence": "low",
            "conditions": "本流程只测精度；性能未测，由编排器收尾 pair 评估。",
        },
        "internal_validation": {
            "self_tested": observed is not None,
            "protocol": (
                f"quantization flow eval_result (AISBench), round {observed['round']}" if observed is not None else None
            ),
            "observed": observed,
        },
        "reversible": True,
        "artifacts": [str(candidate["quantized"])],
    }


def _validate_proposal(proposal: dict[str, Any], rel: str) -> list[str]:
    """出：提案契约错误；tuner 不在 import 面＝空（离线开发跳过）。"""
    try:
        from tuner.domains.result import validate_domain_proposal  # type: ignore
    except ImportError:
        print(f"{AGENT_NAME}: tuner 不在 import 面，跳过提案自检（上机必在）", file=sys.stderr)
        return []
    return [f"{error.path}.{error.field}: {error.message}" for error in validate_domain_proposal(proposal, path=rel)]


def _verify_result(brief: dict[str, Any], result: dict[str, Any]) -> list[str]:
    """出：result 契约错误（含与 brief 的交付纪律对账）。"""
    try:
        from tuner.domains.verify import verify_domain_result  # type: ignore
    except ImportError:
        print(f"{AGENT_NAME}: tuner 不在 import 面，跳过 result 自检（上机必在）", file=sys.stderr)
        return []
    return [f"{error.path}.{error.field}: {error.message}" for error in verify_domain_result(brief, result)]


def work_to_result(
    brief: dict[str, Any],
    workspace: Path,
    started: float | None = None,
    round_no: int | None = None,
    manifest_path: str | None = None,
) -> dict[str, Any]:
    """流产物 → result.json（v1.3 十键；带业务轮授权时升 v1.4 并多 round_usage）。

    顺序固定：释放门 → 汇总 → 提案 → result。任一步不过都不写 result。
    """
    started = started if started is not None else time.time()
    brief_id = _need(brief, "brief_id")
    result_path = Path(str(_need(brief, "process", "result_path")))
    workspace = Path(workspace)
    rounds = _flow_rounds(workspace)
    candidate = _collect_candidate(workspace, round_no, manifest_path)
    final_round = candidate["round"] if candidate["round"] is not None else _final_round({}, rounds)
    baseline = _fp_baseline(workspace, rounds)
    observed = _observed(rounds, final_round, baseline)

    identity = brief.get("identity") or {}
    framework = identity.get("framework") or {}
    nodes = (identity.get("hardware") or {}).get("nodes") or []
    echo = {
        "model_name": (identity.get("model") or {}).get("name"),
        "framework_name": framework.get("name"),
        "framework_version": (framework.get("versions") or {}).get("vllm_ascend"),
        "nodes": [{"host": n.get("host"), "cards": list(n.get("cards") or [])} for n in nodes if isinstance(n, dict)],
    }

    status = "failed"
    proposed: dict[str, Any] | None = None
    rel: str | None = None
    if candidate["ok"] and observed is not None:
        # 发布正结果前必须先释放资源（指南 §3.2）；回执不全＝不写 result。
        problems = release.check_released(workspace)
        if problems:
            raise MappingError("未完成资源释放：" + "；".join(problems))
        exhausted = candidate["manifest"].get("exploration_complete") is False
        status = "partial" if exhausted else "completed"
        proposed = _build_proposal(candidate, brief, observed)
        rel = f"proposals/{proposed['id']}.json"

    claimed: dict[str, Any] = {
        "best_proposal_id": proposed["id"] if proposed is not None else None,
        "claimed_e2e_delta_pct": None,
        "claimed_vs": None,
        "best_round": final_round,
    }

    rounds_log = _iteration_rounds(rounds, final_round, baseline)
    _write(workspace / "work" / "iteration_log.json", {"rounds": rounds_log})

    # 业务轮申报：配额与已跑轮数只认盘上产物（一轮＝一次量化＋一次评测）。
    usage = round_usage.derive(
        brief,
        workspace,
        status,
        exploration_complete=(candidate["manifest"].get("exploration_complete") if candidate["ok"] else None),
    )

    private_state = "work/private_state.json"
    _write(
        workspace / private_state,
        {
            "brief_id": brief_id,
            "candidate": str(candidate["quantized"]),
            "quant_config": str(candidate["quant_config"]),
            "last_status": status,
        },
    )

    ended = time.time()
    result: dict[str, Any] = {
        "schema_version": "1.3",
        "brief_id": brief_id,
        "status": status,
        "identity_echo": echo,
        "proposals": [rel] if rel is not None else [],
        "iteration_log": "work/iteration_log.json",
        "private_state": private_state,
        "claimed_summary": claimed,
        "provenance": {
            "agent": {"name": AGENT_NAME, "version": "0.3.0", "runtime": "python-mapping"},
            "timing": {
                "started": _iso(started),
                "ended": _iso(ended),
                "wall_clock_s": int(ended - started),
                "turns_used": 0,
            },
            "budget_exhausted": status == "partial",
        },
    }
    if usage is not None:
        # round_usage 只在 1.4 下合法（result 契约硬门）。
        result["schema_version"] = "1.4"
        result["round_usage"] = usage
    if status == "partial":
        result["status_detail"] = "预算到点，已交付当前最佳；探索未穷尽（partial）。"
    elif status == "failed":
        if candidate["ok"] and observed is None:
            result["status_detail"] = (
                "有量化产物但没有评测读数（缺轮次 eval_result 或数据集分数）——未测的候选不作为正结果交付。"
            )
        else:
            result["status_detail"] = (
                f"量化产物不齐（quantized={candidate['quantized']}，"
                f"quant_config={candidate['quant_config']}，"
                f"exit_code={candidate['exit_code']}）"
            )

    if proposed is not None and rel is not None:
        errors = _validate_proposal(proposed, rel)
        if errors:
            raise MappingError("提案契约自检未过：" + "；".join(errors))
        _write_atomic(workspace / rel, proposed)

    errors = _verify_result(brief, result)
    if errors:
        raise MappingError("result 契约自检未过：" + "；".join(errors))

    _write_atomic(result_path, result)
    return result


# ─────────────────────────────────────────────────────────────── CLI


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog=f"{AGENT_NAME}.mapping", description="quant 域代理的 brief↔flow 显式映射")
    parser.add_argument("stage", choices=("goal", "result"))
    parser.add_argument("--brief", required=True)
    parser.add_argument("--workspace", default=None, help="缺省取 brief.process.workspace_dir")
    parser.add_argument("--round", type=int, default=None, help="要交卷的轮号；缺省取 work/round_* 最大轮")
    parser.add_argument("--manifest", default=None, help="直接指定轮账本路径（人工救火；优先于 --round）")
    args = parser.parse_args(argv)

    try:
        brief = _load(Path(args.brief))
    except (OSError, ValueError) as exc:
        print(f"{AGENT_NAME}: brief 读不出：{exc}", file=sys.stderr)
        return 2
    workspace = Path(args.workspace or _need(brief, "process", "workspace_dir"))

    try:
        if args.stage == "goal":
            goal = brief_to_goal(brief, workspace)
            _write(workspace / "work" / "goal.json", goal)
            print(json.dumps(goal, ensure_ascii=False))
        else:
            result = work_to_result(brief, workspace, round_no=args.round, manifest_path=args.manifest)
            print(json.dumps({"status": result["status"], "proposals": result["proposals"]}, ensure_ascii=False))
    except MappingError as exc:
        print(f"{AGENT_NAME}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
