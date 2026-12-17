"""Shared CPU fixture builder for kernel tests (not a test module).

从原 test_support.py 抽出的纯夹具构造函数；旧黑盒框架测试（testing/
source_git/iterations/package 等，Phase 3 退役）已随旧模块一并清理，
保留下来的测试（lifecycle/progress/role_profile/launcher）共用此夹具。
"""

import hashlib
import json
import sys
from pathlib import Path

from domain_agents.kernel.contracts import atomic_json


def create_fixture(root: Path) -> tuple[Path, str]:
    workspace = root / "domains/kernel/c0-r1"
    source = workspace / "source"
    source.mkdir(parents=True)
    (source / "kernel.py").write_text("FACTOR = 1\n", encoding="utf-8")
    worker = source / "fixture_test.py"
    reference = root / "inputs/reference.py"
    reference.parent.mkdir(parents=True, exist_ok=True)
    reference.write_text("# Independent golden fixture\n", encoding="utf-8")
    reference_sha = hashlib.sha256(reference.read_bytes()).hexdigest()
    worker.write_text(
        "import argparse,hashlib,json\nfrom pathlib import Path\n"
        "p=argparse.ArgumentParser();p.add_argument('kind');p.add_argument('result');a=p.parse_args()\n"
        "scope={};exec(Path('kernel.py').read_text(),scope)\n"
        "files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('.').iterdir() if p.is_file()}\n"
        "impl={'source_files':files,'loaded_files':{str(Path('kernel.py').resolve()):files['kernel.py']},'fallback':False}\n"
        "value={'implementation':impl}\n"
        "case={'id':'case-1','shape':[4],'dtype':'fixture'}\n"
        "if a.kind=='accuracy':\n"
        f" value.update(precision='pass', reference_sha256={reference_sha!r}, cases=[dict(case,precision='pass',max_abs_error=0,reference_abs_max=1)])\n"
        "if a.kind=='perf':\n"
        " value['cases']=[dict(case,warmup_runs=1,samples_us=[100.0/scope['FACTOR']]*3,paired_baseline_samples_us=[100.0]*3)]\n"
        " base=Path('../evidence/tests/baseline/source.json')\n"
        " if base.is_file(): value['baseline_source_files']=json.loads(base.read_text())\n"
        "Path(a.result).write_text(json.dumps(value))\n", encoding="utf-8")
    ref = "inputs/kernel_context.json"
    plan = {"local_profile": "kernel-local-v0.2", "execution_mode": "cpu_fixture",
            "source_dir": "source", "files": ["kernel.py", "fixture_test.py", "new.py"],
            "implementation_kind": "python", "runtime_files": ["source/kernel.py"],
            "reference_file": str(reference), "reference_sha256": reference_sha,
            "cases": [{"id": "case-1", "shape": [4], "dtype": "fixture", "atol": 0, "rtol": 0}],
            "command_timeout_sec": 5,
            "measurement_protocol": {"unit": "us", "metric": "kernel_avg_us", "synthetic": True,
                                     "shape": [4], "dtype": "fixture", "warmup": 1, "repeat": 3},
            "effective": {"argv": [sys.executable, "fixture_test.py", "effective", "{result_path}"]},
            "accuracy": {"argv": [sys.executable, "fixture_test.py", "accuracy", "{result_path}"]},
            "perf": {"argv": [sys.executable, "fixture_test.py", "perf", "{result_path}"]}}
    atomic_json(root / ref, plan)
    prefix = "domains/kernel/c0-r1"
    resolved = root / "inputs/resolved.json"
    atomic_json(resolved, {"fixture": True})
    brief = {"schema_version": "1.4", "brief_id": "brief-KERNEL-c0-r1", "run_id": "kernel-cpu-demo",
             "domain": "kernel", "entry": "first", "cycle": {"macro_cycle": 0, "round": 1},
             "caller": "spine:tuner_orchestrator@cpu-fixture", "identity": {
                 "model": {"name": "cpu-fixture", "path": str(root / "model")},
                 "framework": {"name": "vllm-ascend", "versions": {
                     "vllm": "fixture", "vllm_ascend": "fixture", "torch_npu": "fixture", "cann": "fixture"}},
                 "hardware": {"topology": "single_node", "nodes": [
                     {"host": "localhost", "role": "head", "npu": "synthetic-not-present", "cards": [0]}]}},
             "objective": {"user_goal": {"declared": False}, "maximize": "throughput_qps",
                           "constraints": {"golden_pass_required": True,
                                           "no_regression_axes": [], "forbidden_changes": ["tp_degree"],
                                           "latency_slo": {}}},
             "workload": {"isl": 1, "osl": 1, "conc": 1, "anchor_point": "localhost:cards-0"},
             "baseline_reference": {"effective_config": {"serving_flags": {}, "env": {},
                 "launch_recipe": str(resolved), "code_edits": []},
                 "launch": {"argv": ["fixture-only"], "env": {}, "recipe_ref": str(resolved), "multi_node": None},
                 "metrics": {"synthetic_fixture_axis": 1.0}, "noise_band_pct": 0, "artifacts_dir": str(root / "baseline")},
             "measurement_protocol": {"judge": {"metric": "throughput_qps", "op": ">=", "value": 0},
                 "scoring": "same-window same-machine pair, median of 3", "warmup_runs": 1,
                 "measure_runs": 3, "golden_check": True, "bench_protocol": {"tool": "synthetic-fixture"},
                 "note": "synthetic CPU fixture, not E2E/NPU"},
             "resource_grant": None, "shared_evidence": {"prior_artifacts": [str(root / ref), str(reference)]},
             "process": {"workspace_dir": prefix, "result_path": f"{prefix}/result.json",
                         "scratch_dir": f"{prefix}/scratch", "evidence_dir": f"{prefix}/evidence",
                         "read_only_paths": [str(root / "inputs")], "deadline_wall_clock_s": 60,
                         "budget": {"max_turns": 10}, "time_budget": None,
                         "prior_state": None}}
    path = root / "handoff_brief.json"
    atomic_json(path, brief)
    return path, ref
