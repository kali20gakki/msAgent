"""Diagnose the deploy-eval service env on 1.95: where the task's env map lands
and what the vllm service process was missing (acl import failure).

Reads the published task (task.jsonl) and the site-packages runtime's service
launcher to find the env plumbing; prints the facts. Read-only.
"""
import json
import os
from pathlib import Path

ROOT = Path("/data1/xm/msagent-token-p1/runs/Qwen2.5-Coder-0.5B-Instruct-12081137")
TASK = ROOT / "a" / "bd-b168e793850c" / "task.jsonl"

rows = [json.loads(l) for l in TASK.read_text(encoding="utf-8").splitlines() if l.strip()]
print(f"task rows: {len(rows)}")
for i, row in enumerate(rows[:4]):
    print(f"[{i}] keys:", sorted(row.keys())[:10])
    site = row.get("site") or {}
    if site:
        print("    site keys:", sorted(site.keys()))
        print("    aisbench_environment:", site.get("aisbench_environment"))
        print("    aisbench_python:", site.get("aisbench_python"))

# 2) the runtime's service launcher: how env is applied to the service process
RT = Path("/usr/local/python3.12.13/lib/python3.12/site-packages/deploy_eval_v2")
hits = []
for py in RT.rglob("*.py"):
    try:
        text = py.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        continue
    if "aisbench_environment" in text or ("environ" in text and "Popen" in text):
        hits.append(str(py))
print("\nruntime files touching env/Popen:")
for h in hits[:8]:
    print("   ", h)

# 3) 打印服务启动处的 env 装配(Popen 附近)
for h in hits[:3]:
    text = Path(h).read_text(encoding="utf-8", errors="ignore")
    idx = text.find("Popen")
    while idx >= 0:
        block = text[max(0, idx - 400):idx + 200]
        if "environ" in block or "env" in block:
            print(f"\n=== {h} around Popen ===")
            print("\n".join(block.splitlines()[-14:]))
            break
        idx = text.find("Popen", idx + 1)
