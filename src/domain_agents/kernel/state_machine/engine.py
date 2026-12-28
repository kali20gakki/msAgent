"""状态机引擎：哈希链校验、原子提交、快照副作用、Resume Digest 与 state.json 投影。

防篡改模型：meta 全部安全相关字段由引擎从「已提交状态链 + 快照指纹」实时重算，
draft 与历史 committed 文件的 meta 均逐字段比对；prev_sha256 链使任何历史篡改
立刻 fail-closed。
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from ..context import contained
from ..contracts import ContractError, atomic_json, read_json
from . import fusion, schemas, spec, validators
from .snapshots import SnapshotStore
from .spec import SCHEMA_VERSION, STATES, TERMINAL, TRANSITIONS, parse_filename, state_filename
from .validators import Ledger, ValidateContext

# state.json 监控投影（与 kernel/progress.py STAGES 保持一致；Phase 2 统一收口）
_PROGRESS_STAGES = ("intake", "source_mapping", "baseline", "analysis", "optimization",
                    "e2e_self_test", "delivery")
_STATE_TO_STAGE = {"setup": "baseline", "plan": "analysis", "implement": "optimization",
                   "verify": "e2e_self_test", "deliver": "delivery", "aborted": "delivery"}


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def state_chain_exists(workspace: Path | str) -> bool:
    """只读：workspace 是否已有合法命名的状态文件（含尚未提交的 draft）。"""
    states = Path(workspace) / "states"
    return states.is_dir() and any(
        parse_filename(path.name) is not None for path in states.glob("*.json"))


def published_round(workspace: Path | str) -> int | None:
    """只读：已提交状态链的最大轮号；无链/读不出返回 None（不替校验说话）。

    外层编排（tuner/executors/domain.py、tuner/monitor.py）用它判断「续跑从哪接」
    与盯守面进度点名；完整哈希链校验仍是 Engine.load_chain 的职责。
    """
    import json as _json

    states = Path(workspace) / "states"
    best: int | None = None
    if not states.is_dir():
        return None
    for path in states.glob("*.json"):
        parsed = parse_filename(path.name)
        if parsed is None:
            continue
        try:
            meta = _json.loads(path.read_text(encoding="utf-8")).get("meta", {})
        except (OSError, ValueError):
            continue
        if not isinstance(meta, dict) or meta.get("status") != "committed":
            continue
        round_no = meta.get("round") if parsed[0] in (*TERMINAL, "setup") else parsed[1]
        if isinstance(round_no, int) and not isinstance(round_no, bool):
            best = round_no if best is None else max(best, round_no)
    return best


@dataclass
class StateFile:
    name: str
    path: Path
    data: dict
    sha256: str

    @property
    def meta(self) -> dict:
        return self.data.get("meta", {})

    @property
    def state(self) -> str:
        return self.meta.get("state", "")

    @property
    def status(self) -> str:
        return self.meta.get("status", "")


@dataclass
class Chain:
    files: list[StateFile] = field(default_factory=list)
    ledger: Ledger = field(default_factory=Ledger)

    @property
    def tip(self) -> StateFile | None:
        return self.files[-1] if self.files else None

    @property
    def committed_tip(self) -> StateFile | None:
        for entry in reversed(self.files):
            if entry.status == "committed":
                return entry
        return None

    @property
    def draft(self) -> StateFile | None:
        tip = self.tip
        return tip if tip is not None and tip.status == "draft" else None


class Engine:
    """一个 workspace 一台状态机。brief 提供基线、预算信息与外层交付门禁。"""

    def __init__(self, workspace: Path | str, brief: dict | None = None,
                 *, now_fn=time.time, e2e_reserve_s: float = 900.0):
        self.workspace = Path(workspace).resolve()
        self.states_dir = self.workspace / "states"
        self.snapshots = SnapshotStore(self.states_dir)
        self.brief = brief
        self.now_fn = now_fn
        self.e2e_reserve_s = float(e2e_reserve_s)

    # ------------------------------------------------------------ 预算信息

    def _budget(self) -> tuple[int | None, float | None, float | None]:
        """(assigned_rounds, deadline_epoch, remaining_s)"""
        process = (self.brief or {}).get("process") or {}
        grant = process.get("round_budget") or {}
        assigned = grant.get("assigned_rounds")
        control = process.get("budget_control") or {}
        deadline = control.get("deadline_epoch")
        remaining = (deadline - self.now_fn()) if isinstance(deadline, (int, float)) else None
        return assigned, deadline if isinstance(deadline, (int, float)) else None, remaining

    # ------------------------------------------------------------ meta 真源

    def _meta_fields(self, state: str, round_no: int, prev: StateFile | None,
                     ledger: Ledger) -> dict:
        assigned, deadline, remaining = self._budget()
        return {
            "schema_version": SCHEMA_VERSION,
            "state": state,
            "round": round_no,
            "prev_file": prev.name if prev else None,
            "prev_sha256": prev.sha256 if prev else None,
            "allowed_next_states": list(TRANSITIONS[state]),
            "verified_best_fingerprint": ledger.verified_best_fingerprint,
            "working_fingerprint": ledger.working_fingerprint,
            "unverified_rounds": sorted(ledger.unverified_rounds),
            "has_unverified_changes": ledger.has_unverified_changes,
            "budget_snapshot": {
                "assigned_rounds": assigned,
                "completed_rounds": ledger.completed_rounds,
                "attempts_started": ledger.attempts_started,
                "deadline_epoch": deadline,
                "remaining_s": remaining,
                "e2e_reserve_s": self.e2e_reserve_s,
            },
        }

    def _compare_meta(self, entry: StateFile, expected: dict, *, committed: bool) -> list[str]:
        meta = entry.meta
        problems: list[str] = []
        for key, want in expected.items():
            if key == "budget_snapshot":
                for sub, subwant in want.items():
                    if sub == "remaining_s":
                        continue  # 时间 volatile：剩余秒数不参与防篡改比对
                    got = (meta.get("budget_snapshot") or {}).get(sub)
                    if got != subwant:
                        problems.append(f"meta.budget_snapshot.{sub}（期望 {subwant!r}，实际 {got!r}）")
                continue
            if meta.get(key) != want:
                problems.append(f"meta.{key}（期望 {want!r}，实际 {meta.get(key)!r}）")
        want_status = "committed" if committed else "draft"
        if meta.get("status") != want_status:
            problems.append(f"meta.status（期望 {want_status!r}，实际 {meta.get('status')!r}）")
        if not committed and meta.get("committed_at") is not None:
            problems.append("meta.committed_at（draft 不得携带）")
        return problems

    # ------------------------------------------------------------ 链加载与重放

    def _apply(self, ledger: Ledger, state: str, round_no: int, data: dict) -> None:
        """把一条已提交状态的业务副作用计入台账（不重放磁盘副作用）。"""
        results = data.get("results", {})
        decision = data.get("decision", {})
        if state == "setup":
            metrics = results.get("baseline_metrics", {})
            ledger.original_fingerprint = results.get("original_fingerprint")
            ledger.verified_best_fingerprint = ledger.original_fingerprint
            ledger.working_fingerprint = ledger.original_fingerprint
            ledger.isolated_root = results.get("isolated_source_root")
            ledger.baseline_median = metrics.get("throughput_qps_median")
            ledger.noise_band_pct = metrics.get("noise_band_pct")
            ledger.prev_verified_median = ledger.baseline_median
        elif state == "plan":
            ledger.plans[round_no] = data
        elif state == "implement":
            ledger.implements[round_no] = data
            outcome = decision.get("outcome")
            if outcome == "local_accepted_defer_e2e":
                ledger.working_fingerprint = results.get("candidate_fingerprint")
                ledger.unverified_rounds.append(round_no)
                ledger.completed_rounds += 1
            elif outcome == "ready_for_verify":
                ledger.working_fingerprint = results.get("candidate_fingerprint")
                ledger.unverified_rounds.append(round_no)
            elif outcome == "local_failed_rollback":
                ledger.attempts_started += 1
        elif state == "verify":
            ledger.verifies[round_no] = data
            prev = ledger.prev_committed
            if (prev and prev[0] == "implement" and prev[1] == round_no
                    and prev[2].get("decision", {}).get("outcome") == "ready_for_verify"):
                ledger.completed_rounds += 1
            if decision.get("round_outcome") == "keep":
                ledger.verified_best_fingerprint = ledger.working_fingerprint
                ledger.prev_verified_median = results.get("metrics", {}).get("throughput_qps_median")
                ledger.verified_best_round = round_no
                ledger.cumulative_delta_pct = results.get("metrics", {}).get("delta_vs_original_pct")
            else:
                ledger.working_fingerprint = ledger.verified_best_fingerprint
            ledger.unverified_rounds = []
        if state == "setup" or (state == "verify" and decision.get("round_outcome") == "keep"):
            reference = results["baseline_metrics" if state == "setup" else "metrics"]
            ledger.prev_verified_latency = {
                axis: reference.get(f"{axis}_ms_median") for axis in ("ttft", "tpot")
            }
        ledger.prev_committed = (state, round_no, data)

    def load_chain(self) -> Chain:
        files: dict[str, StateFile] = {}
        if self.states_dir.is_dir():
            for path in sorted(self.states_dir.glob("*.json")):
                if parse_filename(path.name) is None:
                    continue
                data = read_json(path)
                files[path.name] = StateFile(
                    path.name, path, data, hashlib.sha256(path.read_bytes()).hexdigest())
        chain = Chain()
        if not files:
            return chain
        head = files.get("setup.json")
        if head is None:
            if set(files) == {"aborted.json"}:
                head = files["aborted.json"]
            else:
                raise ContractError("states/ 缺少链头 setup.json")
        ordered = [head]
        while True:
            successors = [f for f in files.values() if f.meta.get("prev_file") == ordered[-1].name]
            if len(successors) > 1:
                raise ContractError(f"状态链分叉: {ordered[-1].name} 存在多个后继")
            if not successors:
                break
            ordered.append(successors[0])
        if len(ordered) != len(files):
            orphans = sorted(set(files) - {f.name for f in ordered})
            raise ContractError(f"状态链存在游离文件: {orphans}")
        if head.meta.get("prev_file") is not None:
            raise ContractError("链头 prev_file 必须为 null")

        # 结构/迁移/哈希链校验 + 台账重放 + meta 防篡改比对
        for index, entry in enumerate(ordered):
            parsed = parse_filename(entry.name)
            state, file_round = parsed
            meta = entry.meta
            if meta.get("schema_version") != SCHEMA_VERSION:
                raise ContractError(f"{entry.name}: schema_version 应为 {SCHEMA_VERSION}")
            if meta.get("state") != state:
                raise ContractError(f"{entry.name}: meta.state 与文件名不符")
            # setup/deliver/aborted 文件名无轮号，轮号以 meta 为准
            round_no = meta.get("round") if state in ("setup", "deliver", "aborted") else file_round
            if meta.get("round") != round_no:
                raise ContractError(f"{entry.name}: meta.round 与文件名不符")
            prev = ordered[index - 1] if index else None
            if prev is not None:
                if meta.get("prev_file") != prev.name or meta.get("prev_sha256") != prev.sha256:
                    raise ContractError(
                        f"{entry.name}: prev_file/prev_sha256 与上一状态不符——历史链被篡改")
                if state not in TRANSITIONS[prev.state]:
                    raise ContractError(f"{entry.name}: 非法迁移 {prev.state} -> {state}")
                want_round = prev.meta["round"] + 1 if state == "plan" else prev.meta["round"]
                if round_no != want_round:
                    raise ContractError(f"{entry.name}: 轮号应为 {want_round}，实际为 {round_no}")
            elif state == "setup" and round_no != 0:
                raise ContractError("setup 轮号必须为 0")
            if index < len(ordered) - 1 and entry.status != "committed":
                raise ContractError(f"{entry.name}: 非链尾文件必须为 committed")
            if entry.status not in ("draft", "committed"):
                raise ContractError(f"{entry.name}: 非法 status {entry.status!r}")

            if entry.status == "committed":
                problems = self._compare_meta(
                    entry, self._meta_fields(state, round_no, prev, chain.ledger), committed=True)
                if problems:
                    raise ContractError(f"{entry.name}: meta 与链上重算不符（疑似篡改）: {problems}")
                schema_errors = schemas.validate(state, entry.data)
                if not schema_errors:
                    schema_errors = fusion.validate(self.workspace, chain.ledger, state, round_no,
                                                    entry.data, replay=True)
                if schema_errors:
                    first = schema_errors[0]
                    raise ContractError(
                        f"{entry.name}: 已提交文件结构校验失败（{len(schema_errors)} 处，"
                        f"首例 {first[0]}: {first[1]}）——历史链被篡改")
                self._apply(chain.ledger, state, round_no, entry.data)
                chain.ledger.committed[entry.name] = (state, round_no, entry.data)
        chain.files = ordered

        # 锚定：链尾台账指纹必须与盘上快照一致
        ledger = chain.ledger
        if ledger.original_fingerprint is not None:
            for name, want in (("original", ledger.original_fingerprint),
                               ("verified_best", ledger.verified_best_fingerprint),
                               ("working", ledger.working_fingerprint)):
                if not self.snapshots.exists(name):
                    raise ContractError(f"快照缺失: states/snapshots/{name}")
                actual = self.snapshots.fingerprint(name)
                if actual != want:
                    raise ContractError(
                        f"快照 {name} 指纹与状态链不符（链上 {want}，盘上 {actual}）——疑似篡改")
        return chain

    # ------------------------------------------------------------ 上下文

    def _context(self, ledger: Ledger, round_no: int) -> ValidateContext:
        assigned, _, remaining = self._budget()
        return ValidateContext(
            workspace=self.workspace, snapshots=self.snapshots, ledger=ledger,
            brief=self.brief, remaining_s=remaining, assigned_rounds=assigned,
            e2e_reserve_s=self.e2e_reserve_s, round_no=round_no)

    def _validate_draft(self, chain: Chain, draft: StateFile) -> list[tuple[str, str]]:
        prev = chain.files[-2] if len(chain.files) >= 2 else None
        state, file_round = parse_filename(draft.name)
        round_no = (draft.meta.get("round", file_round)
                    if state in ("setup", "deliver", "aborted") else file_round)
        expected = self._meta_fields(state, round_no, prev, chain.ledger)
        # brief/时钟派生的易变字段由引擎代为刷新（门禁判断全部走实时值，此处仅展示）
        budget = draft.data["meta"].get("budget_snapshot") or {}
        volatile = expected["budget_snapshot"]
        if any(budget.get(k) != volatile[k]
               for k in ("assigned_rounds", "deadline_epoch", "remaining_s", "e2e_reserve_s")):
            budget.update({k: volatile[k] for k in
                           ("assigned_rounds", "deadline_epoch", "remaining_s", "e2e_reserve_s")})
            draft.data["meta"]["budget_snapshot"] = budget
            atomic_json(draft.path, draft.data)
        errors: list[tuple[str, str]] = []
        for problem in self._compare_meta(draft, expected, committed=False):
            errors.append((problem.split("（")[0],
                           f"meta 为只读区，由状态机从链与快照实时重算——请勿修改：{problem}"))
        errors.extend(schemas.validate(state, draft.data))
        errors.extend(validators.validate(self._context(chain.ledger, round_no), state, draft.data))
        if not errors:
            errors.extend(fusion.validate(self.workspace, chain.ledger, state, round_no,
                                          draft.data, replay=False))
        return errors

    # ------------------------------------------------------------ draft 生成

    def _write_draft(self, state: str, round_no: int, prev: StateFile | None,
                     ledger: Ledger, *, prefill: dict | None = None) -> str:
        meta = self._meta_fields(state, round_no, prev, ledger)
        meta.update({"status": "draft", "created_at": _now_iso(), "committed_at": None})
        # 顶层键序：meta/thinking/results/decision
        body = spec.draft_template(state)
        data = {"meta": meta, "thinking": body["thinking"],
                "results": body["results"], "decision": body["decision"]}
        if prefill:
            for section, values in prefill.items():
                if isinstance(values, dict) and isinstance(data.get(section), dict):
                    data[section].update(values)
        name = state_filename(state, round_no)
        self.states_dir.mkdir(parents=True, exist_ok=True)
        atomic_json(self.states_dir / name, data)
        self._project_state_json(state, round_no)
        return name

    def _next_round(self, state: str, tip: StateFile | None) -> int:
        if state == "plan":
            return (tip.meta["round"] if tip else 0) + 1
        return tip.meta["round"] if tip else 0

    # ------------------------------------------------------------ 提交流程

    def check(self) -> dict:
        chain = self.load_chain()
        draft = chain.draft
        if draft is None:
            raise ContractError("当前没有待提交的 draft（status 查看现状，resume 生成/修复 draft）")
        errors = self._validate_draft(chain, draft)
        return {"ok": not errors, "state_file": f"states/{draft.name}",
                "errors": [{"field": f, "location": m} for f, m in errors]}

    def _side_effects(self, chain: Chain, draft: StateFile) -> None:
        state = draft.state
        results = draft.data["results"]
        decision = draft.data["decision"]
        ledger = chain.ledger
        isolated = self._context(ledger, draft.meta["round"]).isolated_path()
        if isolated is None and state == "setup":
            # setup 提交时台账尚未落地，隔离源码路径取自本状态申报
            isolated = contained(self.workspace, results.get("isolated_source_root", ""))
        if state == "setup":
            fingerprint = self.snapshots.freeze("original", isolated)
            self.snapshots.freeze("verified_best", isolated)
            self.snapshots.freeze("working", isolated)
            results["original_fingerprint"] = fingerprint
        elif state == "implement" and decision.get("outcome") in (
                "local_accepted_defer_e2e", "ready_for_verify"):
            results["candidate_fingerprint"] = self.snapshots.freeze("working", isolated)
        elif state == "verify":
            if decision.get("round_outcome") == "keep":
                self.snapshots.freeze("verified_best", isolated)
            else:
                self.snapshots.freeze("working", isolated)  # isolated 已被核对 == verified_best
        elif state == "deliver":
            receipt = {
                "state": "deliver",
                "committed_rounds": ledger.completed_rounds,
                "final_fingerprint": ledger.verified_best_fingerprint,
                "domain_status": decision.get("domain_status"),
                "stop_reason": decision.get("stop_reason"),
                "created_at": _now_iso(),
            }
            atomic_json(self.workspace / "evidence" / "invocation_receipt.json", receipt)

    def next(self, to_state: str) -> dict:
        if to_state not in STATES:
            raise ContractError(f"未知目标状态: {to_state}")
        chain = self.load_chain()
        draft = chain.draft
        if draft is None:
            raise ContractError("当前没有待提交的 draft")
        if draft.state in TERMINAL:
            if to_state != draft.state:
                raise ContractError(f"终态 {draft.state} 只能提交自身（--to {draft.state}）")
        else:
            if to_state not in TRANSITIONS[draft.state]:
                raise ContractError(
                    f"非法迁移 {draft.state} -> {to_state}（允许: {list(TRANSITIONS[draft.state])}）")
            declared = draft.data.get("decision", {}).get("next_state")
            if declared is not None and declared != to_state:
                raise ContractError(
                    f"decision.next_state={declared} 与 --to {to_state} 不一致")
        errors = self._validate_draft(chain, draft)
        if errors:
            return {"ok": False, "state_file": f"states/{draft.name}", "committed": False,
                    "errors": [{"field": f, "location": m} for f, m in errors]}

        self._side_effects(chain, draft)
        # 冻结 committed（committed_at 写盘后哈希即固定，后继 prev_sha256 锚定它）
        draft.data["meta"]["status"] = "committed"
        draft.data["meta"]["committed_at"] = _now_iso()
        atomic_json(draft.path, draft.data)

        committed_name = draft.name
        prev = StateFile(draft.name, draft.path, draft.data,
                         hashlib.sha256(draft.path.read_bytes()).hexdigest())
        self._apply(chain.ledger, draft.state, draft.meta["round"], draft.data)
        next_draft = None
        if draft.state not in TERMINAL:
            # 非终态提交后总是生成目标状态草稿（含 deliver/aborted 草稿）
            round_no = self._next_round(to_state, prev)
            next_draft = self._write_draft(to_state, round_no, prev, chain.ledger)
        else:
            self._project_state_json(draft.state, draft.meta["round"])
        return {"ok": True, "committed": f"states/{committed_name}",
                "next_draft": f"states/{next_draft}" if next_draft else None,
                "errors": []}

    # ------------------------------------------------------------ abort

    def abort(self, reason: str = "") -> dict:
        chain = self.load_chain()
        tip = chain.tip
        if tip is not None and tip.status == "committed" and tip.state in TERMINAL:
            raise ContractError(f"已处于终态 {tip.state}，无法 abort")
        draft = chain.draft
        if draft is not None and draft.state == "aborted":
            errors = self._validate_draft(chain, draft)
            if errors:
                return {"ok": False, "state_file": f"states/{draft.name}", "committed": False,
                        "errors": [{"field": f, "location": m} for f, m in errors]}
            draft.data["meta"]["status"] = "committed"
            draft.data["meta"]["committed_at"] = _now_iso()
            atomic_json(draft.path, draft.data)
            self._project_state_json("aborted", draft.meta["round"])
            return {"ok": True, "committed": f"states/{draft.name}", "errors": []}
        # 废弃未提交 draft，生成 aborted.json（prefill root_cause）
        if draft is not None:
            draft.path.unlink()
        prev = chain.committed_tip
        round_no = prev.meta["round"] if prev else 0
        name = self._write_draft("aborted", round_no, prev, chain.ledger,
                                 prefill={"thinking": {"root_cause": reason}})
        return {"ok": True, "committed": None, "draft_created": f"states/{name}",
                "message": "aborted.json 草稿已生成——补全 cleanup/回退/负结果后再次执行 abort 提交",
                "errors": []}

    # ------------------------------------------------------------ resume

    def resume(self) -> dict:
        warnings: list[str] = []
        partial_diff: str | None = None
        if not self.states_dir.is_dir() or not any(
                parse_filename(p.name) for p in self.states_dir.glob("*.json")):
            name = self._write_draft("setup", 0, None, Ledger())
            digest = self._digest(Chain(), situation="initialized_fresh",
                                  draft=f"states/{name}", warnings=warnings)
            return {"ok": True, "digest": digest}
        chain = self.load_chain()
        tip = chain.tip
        ledger = chain.ledger
        isolated = self._context(ledger, tip.meta["round"]).isolated_path()

        if tip.status == "committed":
            if tip.state in TERMINAL:
                situation = "terminal"
                draft_name = None
            else:
                next_state = tip.data.get("decision", {}).get("next_state")
                if next_state not in TRANSITIONS[tip.state]:
                    raise ContractError(
                        f"{tip.name}: decision.next_state={next_state!r} 非法，无法自动续跑")
                round_no = self._next_round(next_state, tip)
                draft_name = f"states/{self._write_draft(next_state, round_no, tip, ledger)}"
                situation = "resumed_from_committed"
        else:
            draft_name = f"states/{tip.name}"
            if tip.state == "implement":
                # 高危现场：先备份脏树 diff 再精确还原至 working
                rel = f"evidence/crash_recovery/r{tip.meta['round']:02d}_partial.diff"
                if isolated is not None and isolated.is_dir() and self.snapshots.exists("working"):
                    self.snapshots.backup_diff("working", isolated, self.workspace / rel)
                    partial_diff = rel
                    self.snapshots.restore("working", isolated)
                situation = "recovered_implement_draft"
            elif tip.state == "verify":
                if isolated is not None and isolated.is_dir() and self.snapshots.exists("working"):
                    self.snapshots.restore("working", isolated)
                situation = "recovered_verify_draft"
            elif tip.state == "deliver":
                if isolated is not None and self.snapshots.exists("verified_best"):
                    try:
                        diffs = self.snapshots.diff_against("verified_best", isolated)
                    except (OSError, ContractError) as exc:
                        warnings.append(f"交付恢复时无法核对 verified_best 快照：{exc}")
                        diffs = []
                    if diffs:
                        warnings.append(
                            f"isolated_source_root 与 verified_best 不一致（{len(diffs)} 处），"
                            "宿主将按实际交付的文件安装")
                situation = "resume_deliver_draft"
            elif tip.state in ("setup", "plan"):
                if isolated is not None and self.snapshots.exists("working"):
                    diffs = self.snapshots.diff_against("working", isolated)
                    if diffs:
                        warnings.append(
                            f"isolated_source_root 与 working 不一致（{len(diffs)} 处）——"
                            "未提交改动将在 implement 恢复时被覆盖")
                situation = "resume_draft"
            else:
                situation = "resume_aborted_draft"
        digest = self._digest(chain, situation=situation, draft=draft_name,
                              warnings=warnings, partial_diff=partial_diff)
        return {"ok": True, "digest": digest}

    def _digest(self, chain: Chain, *, situation: str, draft: str | None,
                warnings: list[str], partial_diff: str | None = None) -> dict:
        ledger = chain.ledger
        assigned, deadline, remaining = self._budget()
        history: list[dict] = []
        dead_ends: list[str] = []
        for round_no in sorted(set(ledger.plans) | set(ledger.implements)):
            plan = ledger.plans.get(round_no, {})
            impl = ledger.implements.get(round_no, {})
            verify = ledger.verifies.get(round_no, {})
            entry: dict[str, Any] = {
                "round": round_no,
                "opportunity": plan.get("decision", {}).get("selected_opportunity_id"),
            }
            if verify:
                entry["outcome"] = f"verify_{verify.get('decision', {}).get('round_outcome')}"
            elif impl:
                entry["outcome"] = impl.get("decision", {}).get("outcome")
            history.append(entry)
            for item in impl.get("thinking", {}).get("iterations_and_dead_ends", []):
                if isinstance(item, dict) and item.get("lesson"):
                    dead_ends.append(f"r{round_no:02d}: {item['lesson']}")
            for opp in plan.get("thinking", {}).get("opportunities", []):
                if isinstance(opp, dict) and opp.get("disposition") == "rejected" and opp.get("rejection_basis"):
                    dead_ends.append(f"r{round_no:02d} rejected {opp.get('opportunity_id')}: {opp['rejection_basis']}")
        staged = [{"round": r,
                   "files": [e.get("path") for e in ledger.implements.get(r, {})
                             .get("results", {}).get("modified_files", [])
                             if isinstance(e, dict)]}
                  for r in sorted(ledger.unverified_rounds)]
        last = chain.committed_tip
        return {
            "situation": situation,
            "draft": draft,
            "service_notice": "前次进程已退出且服务已回收，不要假设推理服务仍在线。",
            "budget": {"assigned_rounds": assigned, "completed_rounds": ledger.completed_rounds,
                       "deadline_epoch": deadline, "remaining_s": remaining,
                       "e2e_reserve_s": self.e2e_reserve_s},
            "baseline": {"throughput_qps_median": ledger.baseline_median,
                         "noise_band_pct": ledger.noise_band_pct},
            "verified_best": {"fingerprint": ledger.verified_best_fingerprint,
                              "round": ledger.verified_best_round,
                              "cumulative_delta_pct": ledger.cumulative_delta_pct},
            "working": {"fingerprint": ledger.working_fingerprint,
                        "unverified_rounds": sorted(ledger.unverified_rounds),
                        "staged": staged},
            "history": history,
            "dead_ends": dead_ends,
            "handoff_notes": (last.data.get("decision", {}).get("handoff_notes") if last else None),
            "partial_diff": partial_diff,
            "warnings": warnings,
        }

    # ------------------------------------------------------------ status 与投影

    def status(self) -> dict:
        chain = self.load_chain()
        tip = chain.tip
        draft = chain.draft
        ledger = chain.ledger
        assigned, deadline, remaining = self._budget()
        return {
            "ok": True,
            "initialized": tip is not None,
            "tip": f"states/{tip.name}" if tip else None,
            "tip_status": tip.status if tip else None,
            "draft": f"states/{draft.name}" if draft else None,
            "allowed_next_states": list(TRANSITIONS[draft.state]) if draft else [],
            "ledger": {
                "completed_rounds": ledger.completed_rounds,
                "attempts_started": ledger.attempts_started,
                "unverified_rounds": sorted(ledger.unverified_rounds),
                "has_unverified_changes": ledger.has_unverified_changes,
            },
            "fingerprints": {
                "original": ledger.original_fingerprint,
                "verified_best": ledger.verified_best_fingerprint,
                "working": ledger.working_fingerprint,
            },
            "budget": {"assigned_rounds": assigned, "deadline_epoch": deadline,
                       "remaining_s": remaining, "e2e_reserve_s": self.e2e_reserve_s},
        }

    def _project_state_json(self, state: str, round_no: int) -> None:
        """同步 monitor.py 只读投影（保留既有 execution_id/attempt 等身份字段）。"""
        from domain_agents.common.role_progress import ProgressBusy, exclusive_lock

        path = self.workspace / "state.json"
        # 与 progress.py 心跳/生命周期同一把文件锁，防止读-改-写互相覆盖
        deadline = time.monotonic() + 5
        while True:
            try:
                with exclusive_lock(self.workspace / ".role-state.lock"):
                    self._write_state_json(path, state, round_no)
                return
            except ProgressBusy:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.02)

    def _write_state_json(self, path: Path, state: str, round_no: int) -> None:
        old: dict = {}
        if path.is_file():
            try:
                old = read_json(path)
            except ContractError:
                old = {}
        brief = self.brief or {}
        cycle = brief.get("cycle") or {}
        stage_id = _STATE_TO_STAGE[state]
        index = _PROGRESS_STAGES.index(stage_id)
        old_stages = {row.get("id"): row for row in old.get("stages", []) if isinstance(row, dict)}
        stages = []
        for position, name in enumerate(_PROGRESS_STAGES):
            row = dict(old_stages.get(name) or {"id": name, "visit": 0})
            if position < index:
                row["status"] = "completed"
            elif position == index:
                row["status"] = "running"
                row["visit"] = int(row.get("visit", 0)) + 1
            else:
                row.setdefault("status", "pending")
            stages.append(row)
        now = _now_iso()
        projection = {
            "schema_version": "1.0",
            "workflow": "kernel/v1",
            "run_id": old.get("run_id") or brief.get("run_id"),
            "role_id": "kernel",
            "brief_id": old.get("brief_id") or brief.get("brief_id"),
            "execution_id": old.get("execution_id") or uuid4().hex,
            "parent_execution_id": old.get("parent_execution_id"),
            "cycle": old.get("cycle") or {"macro_cycle": cycle.get("macro_cycle"),
                                          "invocation_no": cycle.get("round")},
            "attempt": old.get("attempt", 1),
            "revision": int(old.get("revision", 0)) + 1,
            "execution_status": old.get("execution_status") or "running",
            "domain_status": None,
            "started_at": old.get("started_at") or now,
            "updated_at": now,
            "heartbeat_at": now,
            "current_stage": stage_id,
            "current_step": None,
            "iteration": round_no,
            "candidate_id": old.get("candidate_id"),
            "best_candidate_id": old.get("best_candidate_id"),
            "message": f"state_machine: {state} r{round_no:02d}",
            "stages": stages,
            "step_progress": None,
            "finalization": old.get("finalization") or {"cleanup": "pending", "delivery_check": "pending"},
            "error": None,
        }
        atomic_json(path, projection)
