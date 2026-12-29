#!/usr/bin/env python3
"""跑门禁用例：按门禁契约直接调用门禁脚本，不依赖引擎。

门禁契约：stdin 收 `{"gate": {...}, "observation": {...}, "state": {...}, ...}`，
stdout 最后一行输出 `{"pass": bool, "reason": str}`。

用法（在本 skill 目录下）：
    python tests/run_cases.py
    python tests/run_cases.py --gate goal_ok
    python tests/run_cases.py --cases-dir tests/cases --flow-root src
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_CASES = HERE / "cases"
DEFAULT_FLOW = HERE.parent / "src"


def absolutize(obj, pkg: Path):
    """用例里的相对路径（workdir/model_path/evidence）按包根绝对化，门禁脚本在自己目录下跑。"""
    if isinstance(obj, dict):
        return {k: absolutize(v, pkg) for k, v in obj.items()}
    if isinstance(obj, list):
        return [absolutize(v, pkg) for v in obj]
    if isinstance(obj, str) and obj and not obj.startswith("/") and "://" not in obj:
        cand = pkg / obj
        try:
            if cand.exists():
                return str(cand.resolve())
        except OSError:
            return obj
    return obj


def run_case(script: Path, payload: dict) -> dict:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    proc = subprocess.run(
        [sys.executable, str(script)],
        input=json.dumps(payload, ensure_ascii=False),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(script.parent),
        env=env,
        timeout=120,
    )
    for line in reversed((proc.stdout or "").strip().splitlines()):
        try:
            out = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(out, dict) and "pass" in out:
            return out
    raise SystemExit(f"门禁输出无效（{script.name}, exit {proc.returncode}）：{(proc.stderr or '')[-400:]}")


def main() -> int:
    ap = argparse.ArgumentParser(description="跑门禁的 accept/reject 用例")
    ap.add_argument("--flow-root", default=str(DEFAULT_FLOW), help="流程目录（含 graph.json 与 gates/）")
    ap.add_argument("--cases-dir", default=str(DEFAULT_CASES), help="用例目录")
    ap.add_argument("--gate", default=None, help="只跑某个门禁")
    args = ap.parse_args()

    flow = Path(args.flow_root).resolve()
    cases = Path(args.cases_dir).resolve()
    if not cases.is_dir():
        print(f"没有用例目录：{cases}")
        return 2

    total, failed = 0, []
    for cdir in sorted(cases.iterdir()):
        if not cdir.is_dir():
            continue
        gid = cdir.name
        if args.gate and gid != args.gate:
            continue
        cfg_path = flow / "gates" / f"{gid}.json"
        if not cfg_path.is_file():
            print(f"[skip] 没有门禁配置：{gid}")
            continue
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        script = flow / cfg["script"]
        gate_payload = {k: v for k, v in cfg.items() if k not in ("kind", "script")}
        for kind, expect in (("accept", True), ("reject", False)):
            for case in sorted((cdir / kind).glob("*.json")):
                payload = json.loads(case.read_text(encoding="utf-8"))
                payload["gate"] = gate_payload
                payload = absolutize(payload, HERE.parent)
                out = run_case(script, payload)
                got = bool(out.get("pass"))
                total += 1
                if got != expect:
                    failed.append(
                        {
                            "gate": gid,
                            "case": f"{kind}/{case.name}",
                            "want": expect,
                            "got": got,
                            "reason": out.get("reason"),
                        }
                    )

    print(f"cases={total} failed={len(failed)}")
    if failed:
        print(json.dumps(failed, ensure_ascii=False, indent=2))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
