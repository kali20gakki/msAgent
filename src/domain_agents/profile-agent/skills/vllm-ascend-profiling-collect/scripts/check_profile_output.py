#!/usr/bin/env python3
"""Check required Ascend PyTorch Profiler output files."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys


CSV_FILES = ("kernel_details.csv", "op_statistic.csv", "step_trace_time.csv")


def profile_dirs(root: pathlib.Path) -> list[pathlib.Path]:
    if not root.is_dir():
        return []
    return sorted(path for path in root.rglob("*_ascend_pt") if path.is_dir())


def check_profile_dir(profile_dir: pathlib.Path) -> tuple[bool, list[str]]:
    output = profile_dir / "ASCEND_PROFILER_OUTPUT"
    errors: list[str] = []
    if not output.is_dir():
        return False, [f"missing directory: {output}"]

    for name in CSV_FILES:
        path = output / name
        if not path.is_file():
            errors.append(f"missing file: {path}")
        elif path.stat().st_size == 0:
            errors.append(f"empty file: {path}")

    db_files = sorted(output.glob("ascend_pytorch_profiler*.db"))
    if not db_files:
        errors.append(f"missing file: {output / 'ascend_pytorch_profiler*.db'}")
    else:
        for path in db_files:
            if path.stat().st_size == 0:
                errors.append(f"empty file: {path}")
    return not errors, errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    try:
        config = json.loads(pathlib.Path(args.config).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: failed to read JSON config: {exc}", file=sys.stderr)
        return 2

    nodes = config.get("nodes", [])
    if not nodes:
        print("ERROR: config.nodes is empty", file=sys.stderr)
        return 2

    failed = 0
    for node in nodes:
        root = pathlib.Path(node["output_dir"])
        dirs = profile_dirs(root)
        node_ok = bool(dirs)
        print(f"[{node.get('name', 'unnamed')}] stage={node.get('stage')} output_dir={root}")
        if not dirs:
            print("  FAIL: no *_ascend_pt directory found")
            failed += 1
            continue
        for profile_dir in dirs:
            ok, errors = check_profile_dir(profile_dir)
            node_ok = node_ok and ok
            print(f"  [{'PASS' if ok else 'FAIL'}] {profile_dir}")
            for error in errors:
                print(f"    - {error}")
        if not node_ok:
            failed += 1

    print(f"\noutput-check: {'PASS' if failed == 0 else f'FAIL ({failed} nodes)'}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
