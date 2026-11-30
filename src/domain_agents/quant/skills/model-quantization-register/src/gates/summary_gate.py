#!/usr/bin/env python3
"""SUMMARY gate: report/index presence + required categories + conclusion."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

from biz import goal as _goal, eval_errors, eval_data, workdir  # noqa: E402

REQUIRED = ("goal", "env", "rounds/quant-config", "adapt", "quant", "eval")


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def emit(passed: bool, reason: str) -> int:
    print(json.dumps({"pass": passed, "reason": reason,
                      "verdict": {"gate_pass": passed}}, ensure_ascii=False))
    return 0


def eval_outcome(work: Path, goal: dict, ctx: dict | None = None,
                 data: dict | None = None) -> str | None:
    """结论以最新一次评测为准；按 goal 的 per_dataset 重算，不看 is_satisfied。

    `data` 由调用方从 context 取（最新一次 EVALUATE 的投影）；没有才回落到轮次目录文件。
    """
    if isinstance(data, dict) and data.get("datasets"):
        errors = eval_errors(goal, data, require_satisfied=True, ctx=ctx)
        return "fail" if errors else "pass"
    rounds = sorted([p for p in work.glob("round_*") if p.is_dir()],
                    key=lambda p: int(p.name.split("_")[1]) if p.name.split("_")[1].isdigit() else 0)
    for rd in reversed(rounds):
        p = rd / "eval_result.json"
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8-sig"))
        except Exception:  # noqa: BLE001
            return None
        fp = work / "fp_baseline.json"
        try:
            fp_data = json.loads(fp.read_text(encoding="utf-8-sig")) if fp.is_file() else None
        except Exception:  # noqa: BLE001
            fp_data = None
        errors = eval_errors(goal, data, require_satisfied=True, fp_data=fp_data, ctx=ctx)
        return "fail" if errors else "pass"
    return None


def report_ok(work: Path, verdict: dict, goal: dict, ctx: dict | None = None,
              data: dict | None = None) -> tuple[bool, str]:
    report = work / "review_report.md"
    index = work / "review_index.md"
    if not report.is_file() or report.stat().st_size == 0:
        return False, "review_report.md missing/empty"
    text = report.read_text(encoding="utf-8", errors="replace")
    if "review_index.md" not in text:
        return False, "report does not reference review_index.md"
    if not index.is_file() or index.stat().st_size == 0:
        return False, "review_index.md missing/empty"
    lines = index.read_text(encoding="utf-8", errors="replace").splitlines()
    present = set()
    missing = []
    bad = []
    header: list[str] | None = None
    for line in lines:
        if not line.startswith("|"):
            continue
        cells = [c.strip().strip("`") for c in line.strip().strip("|").split("|")]
        if not cells:
            continue
        if cells[0] == "category":
            header = cells
            continue
        if cells[0] == "---" or all(set(c) <= {"-", ":"} for c in cells):
            continue
        if header is None:
            return False, "review_index 缺少表头（category / round / path / sha256 / size / audit_ref）"
        if "sha256" not in header:
            return False, "review_index 表头缺少 sha256 列"
        col = {name: i for i, name in enumerate(header)}

        def cell(name: str) -> str:
            i = col.get(name)
            return cells[i] if i is not None and i < len(cells) else ""

        cat, path, digest = cell("category"), cell("path"), cell("sha256")
        present.add(cat)
        if path == "MISSING" or "MISSING" in line:
            if cat in REQUIRED:
                missing.append(cat)
            continue
        if not path:
            bad.append(f"{cat}: path 为空")
            continue
        if path.startswith("context."):
            continue
        target = (work / path).resolve()
        try:
            target.relative_to(work)
        except ValueError:
            bad.append(f"{cat}: 路径越界 {path}")
            continue
        if not target.exists():
            bad.append(f"{cat}: 文件不存在 {path}")
            continue
        if target.is_file() and digest not in {"", "-"} and digest.lower() != sha256_of(target):
            bad.append(f"{cat}: sha256 不符 {path}")
    absent = [c for c in REQUIRED if c not in present]
    if missing or absent:
        return False, f"review_index missing: {missing + absent}"
    if bad:
        return False, "review_index 与产物不符：" + "；".join(bad[:5])
    expected = eval_outcome(work, goal, ctx, data) or verdict.get("run_outcome")
    m = re.search(r"(?im)^\s*(?:结论|conclusion)\s*[:：]\s*(pass|fail)\b", text)
    if not m:
        return False, "report conclusion missing"
    if m.group(1).lower() != expected:
        return False, f"conclusion={m.group(1)} != outcome={expected}"
    return True, "report/index ok"


def main() -> int:
    payload = json.load(sys.stdin)
    gate = payload.get("gate") or {}
    obs = payload.get("observation") or {}
    verdict = payload.get("verdict") or {}
    mode = gate.get("mode", "pass")

    if not payload.get("run_id"):
        report = bool(obs.get("report_ok", True))
        outcome = verdict.get("run_outcome")
        if mode == "pass":
            return emit(report and outcome == "pass", f"report_ok={report} outcome={outcome}")
        if mode == "fail":
            return emit((outcome == "fail" and report) or bool(obs.get("report_retry_exhausted")),
                        f"report_ok={report} outcome={outcome}")
        remaining = int((payload.get("budget") or {}).get("summary_retries", 0))
        return emit(not report and remaining > 0, f"report_ok={report} remaining={remaining}")

    if obs.get("status") != "ok" or obs.get("state_failure"):
        return emit(False, f"observation not ok: {obs.get('status')!r}")
    state = payload.get("state") or {}
    goal = _goal(payload)
    ctx = state.get("context") or {}
    raw_work = ctx.get("workdir")
    if not raw_work:
        return emit(False, "workdir missing")
    work = Path(raw_work).resolve()
    data, _rnd = eval_data(payload)
    ok, reason = report_ok(work, verdict, goal, ctx, data)
    remaining = int((payload.get("budget") or {}).get("summary_retries", 0))
    if not ok:
        if mode == "retry":
            return emit(remaining > 0, f"{reason}; remaining={remaining}")
        if mode == "fail":
            return emit(True, f"{reason}; terminal fail")
        return emit(False, reason)
    if mode == "pass":
        expected = eval_outcome(work, goal, ctx, data) or verdict.get("run_outcome")
        return emit(expected == "pass", f"outcome={expected}")
    if mode == "fail":
        expected = eval_outcome(work, goal, ctx, data) or verdict.get("run_outcome")
        return emit(expected != "pass", f"outcome={expected}")
    return emit(False, f"report valid, no retry needed (remaining={remaining})")


if __name__ == "__main__":
    raise SystemExit(main())

