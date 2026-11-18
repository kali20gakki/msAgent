import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path


def test_decomposition_from_real_sqlite_schema(tmp_path):
    """Exercise packaged scenario rules, DB joins, warmup removal and reports."""
    script = Path(__file__).resolve().parents[2] / (
        "src/domain_agents/common/skills/profiler/model-profiler-breakdown/scripts/decompose.py")
    database = tmp_path / "profiler.db"
    with sqlite3.connect(database) as conn:
        conn.execute("CREATE TABLE STRING_IDS (id INTEGER, value TEXT)")
        conn.executemany("INSERT INTO STRING_IDS VALUES (?, ?)", [(1, "forward"), (2, "vllm.fixture")])
        conn.execute("CREATE TABLE PYTORCH_API (startNs INTEGER, endNs INTEGER, name INTEGER, type INTEGER)")
        conn.executemany("INSERT INTO PYTORCH_API VALUES (?, ?, 1, 50001)",
                         [(n * 10_000_000, n * 10_000_000 + 5_000_000) for n in range(6)])
        conn.execute("CREATE TABLE SESSION_TIME_INFO (startTimeNs INTEGER, endTimeNs INTEGER)")
        conn.execute("INSERT INTO SESSION_TIME_INFO VALUES (0, 60000000)")
    before = database.read_bytes()
    result = subprocess.run([sys.executable, str(script), "--db", str(database),
                             "--framework", "vllm", "--task-type", "inference",
                             "--output-dir", str(tmp_path / "report")],
                            capture_output=True, text=True, encoding="utf-8",
                            env={**os.environ, "PYTHONUTF8": "1"}, timeout=20)
    assert result.returncode == 0, result.stderr
    tree = json.loads((tmp_path / "report/breakdown.json").read_text(encoding="utf-8"))
    stage = next(item for item in tree["children"] if item["name"] == "forward")
    steps = next(item for item in tree["children"] if "num_steps" in item)
    assert stage["count"] == 6
    assert steps["num_steps"] == 6 and steps["num_steady"] == 4
    assert steps["stats"]["p50"] == 5_000_000
    assert (tmp_path / "report/breakdown.html").is_file()
    assert database.read_bytes() == before
