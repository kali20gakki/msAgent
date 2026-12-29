#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""端到端冒烟：用 tests/fixtures 在真引擎里把适配子 flow 从 REUSE 走到 DONE。

和 gate_cases（单门禁）不同，这里验的是**整条链**：发现 flow、建 run、10 个状态的
动作/门禁/routing 都跑一遍（含 `SUMMARY` 这个 agent 状态：模拟 agent 按文档写交付件、
再提交观测），直到终态。不碰真实权重，几秒钟出结果。

用法：
    python tests/smoke_fixture_flow.py            # 用安装后的 flow id
    AGFSM=/path/to/agfsm python tests/smoke_fixture_flow.py
    SMOKE_RUNS=/tmp/smoke python tests/smoke_fixture_flow.py

退出码：0 = 走到 DONE(pass)；1 = 没走到 / 落 FAILED。
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
FIX = PKG / "tests" / "fixtures"
FLOW_ID = os.environ.get("FLOW_ID", "model_adaptation")
AGFSM = os.environ.get("AGFSM") or shutil.which("agfsm") or "agfsm"
RUNS = os.environ.get("SMOKE_RUNS") or tempfile.mkdtemp(prefix="adapt-smoke-")
RUN_ID = "smoke-fixture-1"


def agfsm(*args, flow_root=None):
    cmd = [AGFSM, "--runs-dir", RUNS]
    cmd += ["--flow-root", str(flow_root or PKG)] if flow_root else ["--flow", FLOW_ID]
    cmd += list(args)
    # 引擎强制 stdout 为 utf-8；Windows 默认 GBK 解码会在 reader 线程里抛
    # UnicodeDecodeError，输出被吞掉一半。显式按 utf-8 收。
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return (proc.stdout or "").strip() + (proc.stderr or "").strip()


def jout(text):
    start = text.find("{")
    try:
        return json.loads(text[start:]) if start >= 0 else {}
    except json.JSONDecodeError:
        return {}


def sha(path):
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()


def summary_observation():
    """模拟 agent：按 SUMMARY.md 写证据包与交付件，再自己算 observation。"""
    work = Path(RUNS) / RUN_ID / "work"
    round_dir = work / "round_1"
    round_dir.mkdir(parents=True, exist_ok=True)

    plan = json.loads((work / "adapt_plan.json").read_text(encoding="utf-8"))
    status_of = {}
    for stage, fname in (
        ("BASE", "base_verify.json"),
        ("CALIB", "calib_verify.json"),
        ("UNPACK", "unpack_verify.json"),
        ("SMOOTH", "smooth_verify.json"),
        ("ROTATE", "rotate_verify.json"),
        ("EP", "ep_verify.json"),
    ):
        data = json.loads((work / fname).read_text(encoding="utf-8"))
        status_of[stage] = "skipped" if data.get("skipped") else "ok"
    status_of = {"REUSE": "ok", **status_of}

    evidence_bundle = {
        "schema_version": 2,
        "stages": {
            stage: {"status": st, "verify": {"path": fname, "sha256": sha(work / fname)}}
            for (stage, fname), st in zip(
                [
                    ("BASE", "base_verify.json"),
                    ("CALIB", "calib_verify.json"),
                    ("UNPACK", "unpack_verify.json"),
                    ("SMOOTH", "smooth_verify.json"),
                    ("ROTATE", "rotate_verify.json"),
                    ("EP", "ep_verify.json"),
                ],
                (status_of[s] for s in ("BASE", "CALIB", "UNPACK", "SMOOTH", "ROTATE", "EP")),
            )
        },
        "adapt_plan_sha256": sha(work / "adapt_plan.json"),
        "fingerprint": plan.get("fingerprint") or {},
    }
    (round_dir / "adapt_evidence.json").write_text(
        json.dumps(evidence_bundle, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    base = json.loads((work / "base_verify.json").read_text(encoding="utf-8"))
    result = {
        "schema_version": 2,
        "status": "ok",
        "model_path": base.get("model_path"),
        "model_type": base.get("model_type"),
        "adapter": {
            "key": base.get("adapter_key"),
            "source": base.get("adapter_source"),
            "code_path": base.get("adapter_code_path"),
            "registered": bool(base.get("registered")),
        },
        "protocols": ["ModelInfoInterface", "ModelSlimPipelineInterfaceV1"],
        "conversion": {
            "kind": "python_adapter",
            "adapter_module": base.get("adapter_module"),
            "adapter_class": base.get("adapter_class"),
        },
        "evidence": {"path": "round_1/adapt_evidence.json", "sha256": sha(round_dir / "adapt_evidence.json")},
        "fingerprint": plan.get("fingerprint") or {},
        "stages": status_of,
    }
    (round_dir / "adapt_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "status": "ok",
        "round": 1,
        "adapt_result_path": "round_1/adapt_result.json",
        "adapt_result_sha256": sha(round_dir / "adapt_result.json"),
        "adapt_evidence_path": "round_1/adapt_evidence.json",
        "adapter": result["adapter"],
        "protocols": result["protocols"],
        "stages": status_of,
        "evidence": [{"path": "adapt_plan.json", "sha256": sha(work / "adapt_plan.json")}],
    }


def pick_flow_root():
    """优先走安装后的 flow id（验证 entry point 发现）；没装则退到作者模式。"""
    listed = agfsm("flows", "--list")
    return None if FLOW_ID in listed else PKG


STEPS = [
    ("REUSE", "reuse/required", "adapt_plan.json", {"status": "ok"}),
    (
        "BASE",
        None,
        "base_verify.json",
        {
            "status": "ok",
            "model_type": "Qwen3.6-35B-A3B",
            "model_path": "/data/Qwen3.6-35B-A3B",
            # SUMMARY 汇总时会读这些字段；BASE 门禁本身只看 probe 夹具
            "registered": True,
            "default_fallback": False,
            "is_pipeline_interface_v1": True,
            "adapter_class": "Qwen36VLModelAdapter",
            "adapter_module": "msmodelslim.model.qwen3_6_vl.model_adapter",
            # 交付接缝：SUMMARY 原样搬进 adapt_result.adapter
            "adapter_key": "qwen3_6_vl",
            "adapter_source": "added",
            "adapter_code_path": "msmodelslim/model/qwen3_6_vl/",
        },
    ),
    ("CALIB", "calib/ok", "calib_verify.json", {"status": "ok"}),
    ("UNPACK", "unpack/ok", "unpack_verify.json", {"status": "ok"}),
    ("SMOOTH", "smooth/ok", "smooth_verify.json", {"status": "ok"}),
    ("ROTATE", "rotate/ok", "rotate_verify.json", {"status": "ok"}),
    ("EP", "ep/ok", "ep_verify.json", {"status": "ok"}),
    # agent 步骤：observation 由 skill 侧脚本产出，见 summary_observation()
    ("SUMMARY", None, None, None),
]

EXTRA_EVIDENCE = (
    "float_logits.npy",
    "algo_logits.npy",
    "single_logits.npy",
    "ep_logits.npy",
    "ep_check.log",
    "original_shapes.json",
    "loaded_shapes.json",
)


def main():
    if Path(RUNS).exists():
        shutil.rmtree(RUNS)
    work = Path(RUNS) / RUN_ID / "work"
    flow_root = pick_flow_root()
    print("engine  :", AGFSM)
    print("flow    :", flow_root or FLOW_ID)
    print("runs    :", RUNS)

    ctx = {
        "model_type": "Qwen3.6-35B-A3B",
        "model_path": "/data/Qwen3.6-35B-A3B",
        "practice_path": str(FIX / "practice" / "both.yaml"),
        "device_indices": [0, 1],
        "model_probe_fixture": str(FIX / "probe" / "registered.json"),
        # SUMMARY 把交付件写到 <main_workdir>/round_<round>/；冒烟里就用子 run 自己的 workdir
        "main_workdir": str(work),
        "round": 1,
    }
    ctx_path = Path(RUNS) / "ctx.json"
    ctx_path.parent.mkdir(parents=True, exist_ok=True)
    ctx_path.write_text(json.dumps(ctx, ensure_ascii=False), encoding="utf-8")
    out = agfsm("init", "--run-id", RUN_ID, "--context-file", str(ctx_path), flow_root=flow_root)
    if "workdir" not in out:
        print("init failed:", out[:600])
        return 1

    for state, fixdir, name, extra in STEPS:
        work.mkdir(parents=True, exist_ok=True)
        if state == "SUMMARY":
            obs = summary_observation()
            obs_path = Path(RUNS) / "obs.json"
            obs_path.write_text(json.dumps(obs, ensure_ascii=False), encoding="utf-8")
            agfsm("submit", "--run-id", RUN_ID, "--observation", str(obs_path), flow_root=flow_root)
            adv = jout(agfsm("advance", "--run-id", RUN_ID, flow_root=flow_root))
            cur = jout(agfsm("status", "--run-id", RUN_ID, flow_root=flow_root)).get("state")
            print("{:7s} -> {:18s} state={}".format(state, str(adv.get("status")), cur))
            if adv.get("status") == "terminal":
                verdict = adv.get("verdict") or adv
                ok = verdict.get("terminal") == "DONE" and verdict.get("passed") is True
                deliverable = work / "round_1" / "adapt_result.json"
                print("deliverable:", deliverable, "exists" if deliverable.exists() else "MISSING")
                if not deliverable.exists():
                    ok = False
                print("verdict:", json.dumps(verdict, ensure_ascii=False)[:300])
                return 0 if ok else 1
            continue
        if fixdir:
            for item in (FIX / fixdir).iterdir():
                if item.is_dir():
                    shutil.copytree(item, work / item.name, dirs_exist_ok=True)
                else:
                    shutil.copy2(item, work / item.name)
        else:
            (work / name).write_text(json.dumps(extra, ensure_ascii=False, indent=2), encoding="utf-8")

        evidence = [{"path": name, "sha256": sha(work / name)}]
        for extra_file in EXTRA_EVIDENCE:
            p = work / extra_file
            if p.exists():
                evidence.append({"path": extra_file, "sha256": sha(p)})
        obs = dict(extra)
        obs["evidence"] = evidence
        obs_path = Path(RUNS) / "obs.json"
        obs_path.write_text(json.dumps(obs, ensure_ascii=False), encoding="utf-8")

        agfsm("submit", "--run-id", RUN_ID, "--observation", str(obs_path), flow_root=flow_root)
        adv = jout(agfsm("advance", "--run-id", RUN_ID, flow_root=flow_root))
        cur = jout(agfsm("status", "--run-id", RUN_ID, flow_root=flow_root)).get("state")
        print("{:7s} -> {:18s} state={}".format(state, str(adv.get("status")), cur))
        if adv.get("status") == "terminal":
            verdict = adv.get("verdict") or adv
            ok = verdict.get("terminal") == "DONE" and verdict.get("passed") is True
            deliverable = work / "round_1" / "adapt_result.json"
            print("deliverable:", deliverable, "exists" if deliverable.exists() else "MISSING")
            if not deliverable.exists():
                ok = False
            print("verdict:", json.dumps(verdict, ensure_ascii=False)[:300])
            return 0 if ok else 1
        if adv.get("status") == "blocked":
            print("blocked:", json.dumps(adv, ensure_ascii=False)[:600])
            return 1
    print("did not reach terminal state")
    return 1


if __name__ == "__main__":
    sys.exit(main())
