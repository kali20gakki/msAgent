"""Fusion evidence bound to a selected plan and its local measurements."""

from __future__ import annotations

import math
import runpy
from pathlib import Path

from ..context import contained
from ..contracts import ContractError, read_json
from .snapshots import SnapshotStore, file_sha256
from .validators import Ledger

SCRIPTS = (Path(__file__).resolve().parents[2] / "common/skills/tuner"
           / "operator-fusion-analysis/scripts")


def _artifact(root: Path, ref: str) -> Path:
    if not isinstance(ref, str) or not ref.strip() or Path(ref).is_absolute():
        raise ContractError("融合证据路径必须相对 evidence/ 且非空")
    path = contained(root, ref)
    if not path.is_file() or not path.stat().st_size:
        raise ContractError(f"融合证据文件不存在或为空：{ref}")
    return path


def _assessment(root: Path, analysis: dict, fingerprint: str) -> dict:
    if not isinstance(analysis, dict) or analysis.get("route") != "fusion":
        raise ContractError("选中融合机会须填写 pre_edit_analysis，route=fusion")
    if analysis.get("implementation") != fingerprint:
        raise ContractError("融合分析必须匹配当前 working_fingerprint")
    paths = {key: _artifact(root, analysis.get(key)) for key in
             ("source_evidence", "development_brief", "chain", "assessment")}
    evaluator = runpy.run_path(str(SCRIPTS / "fusion_candidate.py"))
    chain = read_json(paths["chain"])
    result = evaluator["analyze"](chain)
    result["evidence_files"] = evaluator["check_evidence_files"](chain, root, confined=True)
    if result != read_json(paths["assessment"]):
        raise ContractError("融合评估与当前 chain 或证据不一致，请重新运行 fusion_candidate.py")
    if result["feasibility"] != "verified":
        raise ContractError(f"融合可行性未通过：{result['decision']}")
    return {"decision": result["decision"],
            "evidence_sha256": {analysis[key]: file_sha256(path) for key, path in paths.items()}}


_REUSE_PROOF_KEYS = frozenset({
    "profiled_snapshot", "profiled_fingerprint", "working_fingerprint",
    "changed_files", "dependency_files",
})


def _normalized_dependencies(analysis: dict) -> set[str]:
    deps = analysis.get("dependency_files")
    if (not isinstance(deps, list) or not deps
            or not all(isinstance(d, str) and d.strip() for d in deps)):
        raise ContractError("复用过时画像做融合须申报非空 dependency_files"
                            "（融合链依赖闭包的全部源码文件）")
    normalized: set[str] = set()
    for dep in deps:
        path = Path(dep)
        if path.is_absolute() or ".." in path.parts:
            raise ContractError(f"dependency_files 必须为仓库内相对路径: {dep}")
        normalized.add(path.as_posix())
    return normalized


def _relative_files(value, field: str, *, sorted_unique: bool) -> list[str]:
    if not isinstance(value, list) or not value or not all(
            isinstance(item, str) and item.strip() for item in value):
        raise ContractError(f"reuse_disjoint.{field} 应为非空相对路径列表")
    files: list[str] = []
    for item in value:
        path = Path(item)
        if path.is_absolute() or ".." in path.parts or "\\" in item:
            raise ContractError(f"reuse_disjoint.{field} 含非法路径: {item}")
        files.append(item)
    if sorted_unique and files != sorted(set(files)):
        raise ContractError(f"reuse_disjoint.{field} 应为去重排序列表")
    return files


def _assessment_reused(workspace: Path, root: Path, analysis: dict,
                       profiled: str) -> dict:
    """复用过时画像做融合：以逐文件快照 diff 证明上轮改动与融合链依赖闭包不相交。

    指纹等式是过度保守的一刀切；此处把"agent 判断是否受影响"替换为引擎可机械
    验证的不相交证明：changed(画像快照 vs 当前 working) ∩ dependency_files == ∅。
    依赖闭包的完整性仍是 agent 申报责任（漏报由 skill 契约与精度/E2E 门禁兜底），
    但已申报集合与真实改动集的关系由引擎裁定，agent 无法自我放行。

    证明连同计划期 working 指纹写入 fusion_receipt：之后 implement/verify 会推进
    working 快照，状态链重放不能再用届时磁盘上的 diff 推翻历史证明。
    """
    snapshots = SnapshotStore(Path(workspace) / "states")
    tag = next((name for name in ("original", "verified_best")
                if snapshots.exists(name) and snapshots.fingerprint(name) == profiled), None)
    if tag is None:
        raise ContractError("复用画像无对应代码快照（仅 original/verified_best 可比对），"
                            "须对当前 working 重新采集")
    base, current = snapshots.manifest(tag), snapshots.manifest("working")
    changed = {k for k in set(base) | set(current) if base.get(k) != current.get(k)}
    normalized = _normalized_dependencies(analysis)
    unknown = sorted(normalized - set(base) - set(current))
    if unknown:
        raise ContractError(f"dependency_files 含代码树中不存在的文件: {unknown[:3]}")
    overlap = sorted(changed & normalized)
    if overlap:
        raise ContractError(f"上轮改动已触及融合链依赖文件，须重新采集: {overlap}")
    receipt = _assessment(root, analysis, profiled)
    receipt["reuse_disjoint"] = {
        "profiled_snapshot": tag,
        "profiled_fingerprint": profiled,
        "working_fingerprint": snapshots.fingerprint("working"),
        "changed_files": sorted(changed),
        "dependency_files": sorted(normalized),
    }
    return receipt


def _replayed_reuse_receipt(workspace: Path, root: Path, analysis: dict,
                            profiled: str, stored_receipt: dict | None) -> dict:
    """重放复用过时画像的 plan：校验已落链证明，不依赖当前 working 快照。

    证据静态评估（decision/evidence_sha256）仍实时重算；reuse_disjoint 是计划期
    事实，按结构自洽校验；仅当盘上快照仍等于计划期状态时额外复核 diff 证明。
    """
    proof = stored_receipt.get("reuse_disjoint") if isinstance(stored_receipt, dict) else None
    if not isinstance(proof, dict) or set(proof) != _REUSE_PROOF_KEYS:
        raise ContractError("融合证据与提交时的哈希不一致：缺少 reuse_disjoint 证明")
    tag = proof.get("profiled_snapshot")
    if tag not in ("original", "verified_best"):
        raise ContractError(f"reuse_disjoint.profiled_snapshot 非法: {tag!r}")
    if proof.get("profiled_fingerprint") != profiled:
        raise ContractError("reuse_disjoint.profiled_fingerprint 与画像指纹不符")
    working_fp = proof.get("working_fingerprint")
    if not isinstance(working_fp, str) or not working_fp.startswith("sha256:"):
        raise ContractError("reuse_disjoint.working_fingerprint 应为 sha256 指纹")
    normalized = _normalized_dependencies(analysis)
    deps = _relative_files(proof.get("dependency_files"),
                           "dependency_files", sorted_unique=True)
    if deps != sorted(normalized):
        raise ContractError("reuse_disjoint.dependency_files 与 pre_edit_analysis 不一致")
    changed = _relative_files(proof.get("changed_files"),
                              "changed_files", sorted_unique=True)
    if set(changed) & normalized:
        raise ContractError("reuse_disjoint.changed_files 与依赖闭包相交")
    snapshots = SnapshotStore(Path(workspace) / "states")
    if (snapshots.exists("working")
            and snapshots.fingerprint("working") == working_fp
            and snapshots.exists(tag)
            and snapshots.fingerprint(tag) == profiled):
        base, current = snapshots.manifest(tag), snapshots.manifest("working")
        actual = sorted(k for k in set(base) | set(current)
                        if base.get(k) != current.get(k))
        if actual != changed:
            raise ContractError("reuse_disjoint.changed_files 与快照 diff 不一致")
    receipt = _assessment(root, analysis, profiled)
    receipt["reuse_disjoint"] = proof
    return receipt


def _measurement(root: Path, perf: dict, opportunity_id: str) -> dict:
    path = _artifact(root, perf.get("paired_performance"))
    spec = read_json(path)
    if spec.get("candidate_id") != opportunity_id:
        raise ContractError("配对性能 candidate_id 必须匹配本轮 selected_opportunity_id")
    checker = runpy.run_path(str(SCRIPTS / "check_paired_performance.py"))
    result = checker["check"](spec, root)
    for key in ("baseline_us", "candidate_us"):
        if not math.isclose(result[key], perf[key]):
            raise ContractError(f"{key} 与配对样本中位数不一致")
    return {"paired_sha256": file_sha256(path), "evidence_sha256": result["evidence_files"]}


def validate(workspace: Path, ledger: Ledger, state: str, round_no: int, data: dict,
             *, replay: bool) -> list[tuple[str, str]]:
    """Compute receipts on draft validation and compare them on chain replay."""
    if state not in ("plan", "implement"):
        return []
    plan = data if state == "plan" else ledger.plans.get(round_no)
    if not plan or plan["decision"]["next_state"] != "implement":
        return []
    opportunities = plan["thinking"]["opportunities"]
    index, selected = next((i, o) for i, o in enumerate(opportunities)
                           if o["disposition"] == "selected")
    analysis = selected.get("pre_edit_analysis")
    if selected["category"] != "fusion" and not (
            isinstance(analysis, dict) and analysis.get("route") == "fusion"):
        return []
    # Older kernel-state/v1 plans had a fusion category but no analysis contract.
    # Only grandfather previously committed plans, never a new plan draft.
    if (replay or state == "implement") and "pre_edit_analysis" not in selected and (
            "fusion_receipt" not in plan["results"]):
        return []
    results = data["results"]
    field = (f"thinking.opportunities[{index}].pre_edit_analysis" if state == "plan"
             else "results.local_performance.paired_performance")
    try:
        root = contained(workspace, "evidence")
        if state == "plan":
            profiled = results["profiled_fingerprint"]
            if profiled == ledger.working_fingerprint:
                receipt = _assessment(root, analysis, ledger.working_fingerprint)
            elif replay:
                receipt = _replayed_reuse_receipt(
                    workspace, root, analysis, profiled, results.get("fusion_receipt"))
            else:
                receipt = _assessment_reused(workspace, root, analysis, profiled)
        else:
            perf = results["local_performance"]
            if not isinstance(perf, dict):
                raise ContractError("local_performance 必须为对象")
            if not perf["measured"] and data["decision"]["outcome"] == "local_failed_rollback":
                return []
            receipt = _measurement(root, perf, selected["opportunity_id"])
    except (ValueError, OSError, OverflowError) as exc:
        return [(field, str(exc))]
    if replay:
        if results.get("fusion_receipt") != receipt:
            return [(field, "融合证据与提交时的哈希不一致")]
    else:
        results["fusion_receipt"] = receipt
    return []
