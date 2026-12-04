"""Build domain-contract results, keeping local op measurements as claims."""

from __future__ import annotations

import hashlib
import time
from datetime import UTC, datetime, timezone

from . import __version__
from .artifacts import commit_result, identity_echo, pack
from .context import KernelContext
from .contracts import ContractError, atomic_json, finite_number, read_json
from .domain_contract import validate_proposal


def baseline_files(context, plan: dict) -> list[dict]:
    """Recover the complete prior code edit set from an explicit frozen inventory."""
    edits = context.brief["baseline_reference"]["effective_config"]["code_edits"]
    if not edits:
        return []
    ref = plan.get("baseline_inventory_file")
    if not ref:
        raise ContractError("existing code_edits require baseline_inventory_file; refusing to drop history")
    inventory = read_json(context.evidence_reference(ref))
    files = inventory.get("files")
    if not isinstance(files, list):
        raise ContractError("baseline inventory requires files")
    declared = {}
    from .artifacts import relative_path
    for entry in files:
        if not isinstance(entry, dict) or set(entry) != {"path", "sha256", "content"}:
            raise ContractError("baseline inventory files require path/sha256/content")
        relative_path(context.workspace, entry["path"])
        if not isinstance(entry["content"], str) or hashlib.sha256(entry["content"].encode()).hexdigest() != entry["sha256"]:
            raise ContractError("baseline inventory content fingerprint mismatch")
        if entry["path"] in declared:
            raise ContractError("duplicate baseline inventory file")
        declared[entry["path"]] = entry
    expected = {}
    for edit in edits:
        if not isinstance(edit.get("path"), str) or not isinstance(edit.get("sha256"), str):
            raise ContractError("prior code_edits must identify path/sha256 for complete snapshot delivery")
        expected[edit["path"]] = edit["sha256"]
    if {p: f["sha256"] for p, f in declared.items()} != expected:
        raise ContractError("baseline inventory does not exactly cover prior code_edits")
    snapshot = read_json(context.scratch / "baseline-source/manifest.json")["files"]
    for name, entry in declared.items():
        if name in plan["files"] and snapshot.get(name) != entry["sha256"]:
            raise ContractError("prepared baseline differs from the cumulative inventory")
    return files


def result_object(context: KernelContext, *, status: str, detail: str,
                  proposals: list[str], turns_used: int, runtime: str,
                  budget_exhausted: bool, iteration_log: str | None = None,
                  best_proposal_id: str | None = None,
                  claimed_latency: dict | None = None,
                  claimed_throughput: dict | None = None) -> dict:
    if type(turns_used) is not int or turns_used < 0:
        raise ContractError("turns_used must be a known nonnegative integer, never a fabricated default")
    if not runtime.strip():
        raise ContractError("runtime must identify the actual caller")
    state = context.start()
    now = time.time()
    elapsed = now - state["started_epoch"]
    if elapsed < 0:
        raise ContractError("clock moved backwards")
    quota_fields = {}
    if context.brief["process"].get("round_budget") is not None:
        from .round_budget import usage
        decision_path = context.evidence / "workflow/decision.json"
        decision = read_json(decision_path) if decision_path.exists() else {}
        cap = context.brief["process"]["round_budget"].get("semantics") == "cap"
        reason = ("needs_input" if status == "needs_input" else "execution_failed" if status == "failed"
                  else "partial_delivery" if status == "partial"
                  else "time_exhausted" if budget_exhausted and not cap
                  else {"budget": "time_exhausted", "candidates_exhausted": "candidates_exhausted",
                        "attempt_limit": "attempt_limit", "max_rounds": "max_rounds", "goal_reached": "goal_reached",
                        "no_gain": "no_gain", "insufficient_time_for_next_round": "insufficient_time_for_next_round",
                        "estimate_unavailable": "estimate_unavailable"}.get(decision.get("stop_reason"), "execution_failed"))
        quota_fields["round_usage"] = usage(context, reason=reason)
    return {"schema_version": "1.4" if quota_fields else "1.3", **quota_fields, "brief_id": context.brief["brief_id"],
            "status": status, "status_detail": detail, "identity_echo": identity_echo(context),
            "proposals": proposals, "iteration_log": iteration_log, "private_state": None,
            # claimed_latency 只在调用方给了才落键（缺席合法——支持库自己
            # 不测 E2E/延迟，测了的是绕过支持库自跑 pair 的代理；给它一个
            # 契约位置，免得它自造表外键把整卷拖进拒收）
            "claimed_summary": {"best_proposal_id": best_proposal_id,
                                "claimed_e2e_delta_pct": None, "claimed_vs": None, "best_round": None,
                                **({"claimed_latency": claimed_latency}
                                   if claimed_latency is not None else {}),
                                # 同理：吞吐的两个绝对读数（算出 delta 的原始数）
                                # 给个契约位，免得被塞进 claimed_vs 自由文本——
                                # 那里的数字机器读不出来
                                **({"claimed_throughput": claimed_throughput}
                                   if claimed_throughput is not None else {})},
            "provenance": {"agent": {"name": "kernel-agent", "version": __version__, "runtime": runtime},
                           "timing": {"started": state["started"],
                                      "ended": datetime.fromtimestamp(now, UTC).isoformat(),
                                      "wall_clock_s": int(elapsed), "turns_used": turns_used},
                           "budget_exhausted": budget_exhausted}}


def _iteration_rounds(context: KernelContext, *, kept_label: str | None,
                      kind: str,
                      round_latency: dict | None = None) -> tuple[list[dict], int | None]:
    """Assemble the contract-shaped iteration log from the local round account.

    Returns (rounds, best_round). Reads evidence/local_iteration_log.json;
    a missing/unreadable local account yields ([], None) rather than raising:
    an agent may have iterated without the support library, and a negative
    result must still be deliverable.

    Operator-level fields (user ruling 11-17): the local account already holds
    ``kernel_avg_us`` per round, and the baseline round is in there too, so the
    relative change is computable here instead of being thrown away. The E2E
    column stays null on purpose -- a kernel 20% faster is not E2E 20% faster,
    and ``claimed_e2e_delta_pct`` is an E2E-named field. Mixing the two
    measures in one field would make the spine's "sum of self-reported" column
    read as an E2E claim the agent never made.

    Per-round latency (user ruling 11-18): ``ttft_ms``/``tpot_ms`` plus their
    reduction against the baseline round. **Two levels live in one row** --
    ``kernel_avg_us`` is operator level (microseconds, one kernel) while
    ``ttft_ms``/``tpot_ms`` are end-to-end (milliseconds, whole service); the
    keys are named so the unit tells them apart. The support library cannot
    measure these itself (its plan has no E2E stage), so they come either from
    the agent writing them into the local account, or from ``round_latency``
    (label -> axis readings) handed in at delivery time. Absent on both paths
    means the keys stay out -- no null placeholders.
    """
    try:
        local_log = read_json(context.evidence / "local_iteration_log.json")
    except (ContractError, OSError, ValueError):
        return [], None
    entries = local_log.get("rounds") if isinstance(local_log, dict) else None
    if not isinstance(entries, list):
        return [], None

    def _us(entry: object) -> float | None:
        value = entry.get("kernel_avg_us") if isinstance(entry, dict) else None
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None

    baseline_us = next(
        (_us(e) for e in entries if isinstance(e, dict) and e.get("label") == "baseline"),
        None,
    )
    injected = round_latency if isinstance(round_latency, dict) else {}

    def _latency(entry: dict) -> dict[str, float]:
        """出：该轮的延迟读数（毫秒，两轴）——注入值优先于本地账自带值。"""
        label = str(entry.get("label") or "")
        merged: dict[str, float] = {}
        for source in (entry, injected.get(label) or {}):
            if not isinstance(source, dict):
                continue
            for axis in ("ttft_ms", "tpot_ms"):
                value = source.get(axis)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    merged[axis] = float(value)
        return merged

    baseline_latency = next(
        (
            _latency(e)
            for e in entries
            if isinstance(e, dict) and e.get("label") == "baseline"
        ),
        {},
    )
    rounds: list[dict] = []
    best_round: int | None = None
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("label") == "baseline":
            continue
        kept = kept_label is not None and entry.get("label") == kept_label
        avg_us = _us(entry)
        delta_pct = None
        if avg_us is not None and baseline_us is not None and baseline_us > 0:
            # 算子耗时降低＝正收益（与吞吐同向，读者不必再换算符号）
            delta_pct = round((baseline_us - avg_us) / baseline_us * 100.0, 3)
        rounds.append({
            "round": len(rounds) + 1,
            "title": entry.get("label"),
            "kind": kind,
            "proposal_id": kept_label if kept else None,
            # E2E 列留 null：口径不混（见 docstring）
            "claimed_e2e_delta_pct": None,
            "claimed_vs": None,
            # 算子级性能（新开，用户裁 11-17）
            "kernel_avg_us": avg_us,
            "kernel_delta_pct": delta_pct,
            "kernel_vs": "baseline" if delta_pct is not None else None,
            # 精度结果：判读结论＋逐 case 判据落在 validation 件里（指针已带）
            "precision_pass": entry.get("precision_pass"),
            "measured_ok": entry.get("ok"),
            "kept_internally": kept,
            "validation": entry.get("validation"),
        })
        # 延迟两轴（E2E 毫秒级，与同行的算子级微秒分属两个层级——键名自带
        # 单位以示区别）；只在有读数时落键，缺席不写 null 占位
        latency = _latency(entry)
        for axis in ("ttft_ms", "tpot_ms"):
            now = latency.get(axis)
            if now is None:
                continue
            rounds[-1][axis] = now
            before = baseline_latency.get(axis)
            if before is not None and before > 0:
                # 降幅为正（延迟越低越好，与 kernel_delta_pct 同向）
                rounds[-1][f"{axis[:-3]}_reduction_pct"] = round(
                    (before - now) / before * 100.0, 3
                )
        if kept:
            best_round = rounds[-1]["round"]
    return rounds, best_round


def deliver(context: KernelContext, plan_ref: str, label: str, *, summary: str,
            rationale: str, expected_metric: str, expected_delta_pct: float,
            conditions: str, turns_used: int, runtime: str,
            claimed_latency: dict | None = None,
            claimed_throughput: dict | None = None,
            round_latency: dict | None = None,
            status: str = "completed", confidence: str = "low") -> dict:
    if status not in {"completed", "partial"}:
        raise ContractError("deliver requires completed/partial; use negative-result for no-proposal statuses")
    from .model_loop import delivery_stop_report, RESERVE_SECONDS
    budget_exhausted = context.remaining(allow_expired=True) <= RESERVE_SECONDS
    if context.brief["process"].get("round_budget"):
        delivery_stop_report(context, result_object(context, status=status, detail=summary, proposals=[],
                            turns_used=turns_used, runtime=runtime, budget_exhausted=budget_exhausted))
    else:
        delivery_stop_report(context, {"status": status})
    finite_number(expected_delta_pct, "expected_effect.delta_pct")
    plan = context.plan(plan_ref)
    grant = context.brief["resource_grant"]
    effective = context.brief["baseline_reference"]["effective_config"]
    prior_files = baseline_files(context, plan) if grant else []
    report = pack(context, plan_ref, label, summary=summary)
    directory = context.evidence / "packages" / label
    files = []
    for file in report["files"]:
        if file["operation"] == "delete":
            raise ContractError("v1.2 files does not encode deletion; use the package manifest with an explicit compatible consumer")
        try:
            content = (directory / "files" / file["path"]).read_bytes().decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ContractError("v1.2 inline content cannot encode binary files; use the package manifest with an explicit compatible consumer") from exc
        files.append({"path": file["path"], "sha256": file["sha256"], "content": content})
    if grant:
        combined = {entry["path"]: entry for entry in prior_files}
        combined.update({entry["path"]: entry for entry in files})
        files = list(combined.values())
    claim = report["internal_validation"]
    kind = "config_snapshot" if grant is not None else "files"
    proposal = {"id": label, "priority": 1, "title": summary,
                "kind": kind,
                "change": {"serving_flags": dict(effective["serving_flags"]) if grant else {},
                           "env": dict(effective["env"]) if grant else {}, "files": files},
                "rationale": rationale, "evidence_refs": [str(context.workspace / p) for p in report["evidence"]],
                "expected_effect": {"metric": expected_metric, "delta_pct": expected_delta_pct,
                                    "confidence": confidence, "conditions": conditions},
                "internal_validation": {"self_tested": True,
                                        "protocol": report["measurement_protocol"], "observed": claim},
                "reversible": True,
                "artifacts": [(directory / "package_manifest.json").relative_to(context.evidence).as_posix()]}
    validate_proposal(proposal)
    proposal_path = context.writable(context.workspace / "proposals" / f"{label}.json")
    if proposal_path.exists():
        raise ContractError("proposal already exists")
    atomic_json(proposal_path, proposal)
    rounds, best_round = _iteration_rounds(context, kept_label=label, kind=kind,
                                           round_latency=round_latency)
    log_path = context.writable(context.evidence / "iteration_log.json")
    atomic_json(log_path, {"schema_version": "1.3", "rounds": rounds,
                           "best_round": best_round})
    result = result_object(context, status=status, detail=summary,
                           proposals=[proposal_path.relative_to(context.workspace).as_posix()],
                           turns_used=turns_used, runtime=runtime, budget_exhausted=budget_exhausted,
                           iteration_log=log_path.relative_to(context.workspace).as_posix(),
                           best_proposal_id=label, claimed_latency=claimed_latency,
                           claimed_throughput=claimed_throughput)
    commit_result(context, result)
    return result


def negative_result(context: KernelContext, *, status: str, detail: str,
                    turns_used: int, runtime: str, budget_exhausted: bool = False,
                    claimed_latency: dict | None = None,
                    claimed_throughput: dict | None = None,
                    round_latency: dict | None = None) -> dict:
    if status not in {"needs_input", "exhausted", "failed"}:
        raise ContractError("negative status must be needs_input/exhausted/failed")
    if not detail.strip():
        raise ContractError("negative result requires a reason in status_detail")
    from .model_loop import validate_model_stop
    if context.brief["process"].get("round_budget"):
        validate_model_stop(context, result_object(context, status=status, detail=detail, proposals=[],
                            turns_used=turns_used, runtime=runtime, budget_exhausted=budget_exhausted))
    else:
        validate_model_stop(context, {"status": status})
    # 负结果同样交账（用户裁 11-17 的算子级面）：「我试了这些、都不行」
    # 正是 exhausted 最有价值的部分，此前这条路一个字都不交——本地账在场
    # 就汇总一份，缺席（没走支持库迭代/没迭代过）则照旧为 null。
    rounds, best_round = _iteration_rounds(context, kept_label=None, kind="files",
                                           round_latency=round_latency)
    log_ref = None
    if rounds:
        log_path = context.writable(context.evidence / "iteration_log.json")
        atomic_json(log_path, {"schema_version": "1.3", "rounds": rounds,
                               "best_round": best_round})
        log_ref = log_path.relative_to(context.workspace).as_posix()
    result = result_object(context, status=status, detail=detail, proposals=[],
                           turns_used=turns_used, runtime=runtime, budget_exhausted=budget_exhausted,
                           iteration_log=log_ref, claimed_latency=claimed_latency,
                           claimed_throughput=claimed_throughput)
    commit_result(context, result)
    return result
