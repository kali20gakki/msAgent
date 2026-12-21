#!/usr/bin/env python3
"""QUANTIZE script action.

由 AGFSM 启动；只调用现有 msmodelslim CLI，不修改 msmodelslim 仓。
输入全部来自业务自己写在 workdir 里的文件，引擎不传业务参数：
  goal.json           model_path / save_path / device_type / device_indices
  round_<N>/strategy.json   round / quant_config.path
  adapt_result.json   model_type（可选）
  goal.json 是唯一目标事实来源（model_path / save_path / device_type / device_indices / model_type）
输出：stdout 最后一行 observation JSON；work/logs 下留持久化日志。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def latest_round(work: Path) -> int:
    best = 0
    for p in work.glob("round_*"):
        m = re.fullmatch(r"round_(\d+)", p.name)
        if m and p.is_dir():
            best = max(best, int(m.group(1)))
    return best


def map_code(code: int | None) -> str:
    if code in {100, 101, 102, 103}:
        return "env_retryable"
    if code in {200, 202, 203, 301, 302}:
        return "strategy_invalid"
    if code == 201:
        return "adapter_or_model"
    if code in {204, 400, 500}:
        return "fatal"
    if code in {300, 303}:
        return "transient"
    return "unknown"


def parse_log(text: str) -> tuple[int | None, str | None, str]:
    typ = None
    code = None
    for m in re.finditer(r"(?P<type>[A-Za-z_][\w.]*(?:Error|Exception)):\s*Code:\s*(?P<code>\d+)", text):
        typ, code = m.group("type"), int(m.group("code"))
    if code is None:
        m = re.search(r"Code:\s*(\d+)", text)
        if m:
            code = int(m.group(1))
    if code is None:
        m = re.search(r"\[(?P<type>[A-Za-z_][\w.]*(?:Error|Exception))\]\s*Code:\s*(?P<code>\d+)", text)
        if m:
            typ, code = m.group("type"), int(m.group("code"))
    message = ""
    if code is not None:
        line = next((ln.strip() for ln in text.splitlines() if f"Code: {code}" in ln), "")
        message = line[:500]
    return code, typ, message


def _grant_card(indices) -> int:
    """brief 的物理卡号，直传给 msmodelslim（可见集钉死由子进程 env 摘掉）。

    脊柱用 ASCEND_RT_VISIBLE_DEVICES 钉住授权卡集，msmodelslim 的 quant schema
    只认可见集内的序号，故本脚本在启动 msmodelslim 时〔只对子进程〕去掉该变量，
    让它看见全卡、按物理号执行；父进程环境不动，后续评测/服务仍受脊柱钉控。

    仍保留一致性断言：卡号不在钉住的可见集内＝脊柱环境与 brief.resource_grant
    装配不一致，fail-closed 报错，不猜默认卡。
    只取首个卡号：当前流程按单卡量化，多卡的整表传递留待需要时扩展。
    """
    card = int(indices[0])
    raw = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
    if not raw.strip():
        return card
    visible = [int(x) for x in raw.replace(" ", ",").split(",") if x != ""]
    if card not in visible:
        raise ValueError(
            "grant card %s not in ASCEND_RT_VISIBLE_DEVICES=%r; spine env and brief.resource_grant disagree"
            % (card, raw)
        )
    return card


def resolve_inputs(work: Path) -> tuple[dict | None, dict]:
    """从业务文件装配本次量化参数；装配不出来就返回 (None, 缺失说明)。"""
    goal = read_json(work / "goal.json")
    rnd = latest_round(work)
    strategy = read_json(work / f"round_{rnd}" / "strategy.json")
    if strategy.get("round"):
        try:
            rnd = int(strategy["round"])
        except (TypeError, ValueError):
            pass
    if rnd <= 0:
        rnd = 1
    adapt = read_json(work / f"round_{rnd}" / "adapt_result.json")
    if not adapt:
        adapt = read_json(work / "adapt_result.json")

    config_rel = ((strategy.get("quant_config") or {}).get("path"))
    config_path = Path(config_rel) if config_rel else Path(f"round_{rnd}/quant_config.yaml")
    if not config_path.is_absolute():
        config_path = work / config_path

    save_rel = goal.get("save_path") or f"round_{rnd}/quantized"
    # 多轮时 goal 里的 round_1/quantized 要跟当前 round 走，避免覆盖上一轮产物
    if re.fullmatch(r"round_\d+/quantized", str(save_rel)):
        save_rel = f"round_{rnd}/quantized"
    save_path = Path(str(save_rel))
    if not save_path.is_absolute():
        save_path = work / save_path

    args = {
        "model_path": goal.get("model_path"),
        "save_path": save_path,
        "config_path": config_path,
        "device": goal.get("device_type"),
        "model_type": adapt.get("model_type") or goal.get("model_type"),
        "round": rnd,
        "timeout_sec": int(goal.get("timeout_sec") or 7200),
        "trust_remote_code": bool(goal.get("trust_remote_code", False)),
    }
    indices = goal.get("device_indices") or []
    if indices:
        # 物理卡号直传；msmodelslim 子进程会摘掉可见集钉死（见 child_env）
        args["device_id"] = _grant_card(indices)
    missing = [k for k in ("model_path", "device", "model_type") if not args.get(k)]
    if not args["config_path"].is_file():
        missing.append("config_path")
    if missing:
        return None, {"missing": missing}
    return args, {}


def main() -> int:
    run_dir = Path(os.environ["AGFSM_RUN_DIR"])
    work = run_dir / "work"
    work.mkdir(parents=True, exist_ok=True)

    args, err = resolve_inputs(work)
    if args is None:
        print(json.dumps({
            "status": "failed",
            "state_failure": "strategy_invalid",
            "source": {"kind": "script", "code": "missing_inputs", "message": f"缺少业务输入：{err}"},
        }, ensure_ascii=False))
        return 0

    config_path: Path = args["config_path"]
    save_path: Path = args["save_path"]
    save_path.parent.mkdir(parents=True, exist_ok=True)

    quant_config_evidence = work / "quant_config.yaml"
    quant_config_evidence.write_bytes(config_path.read_bytes())
    quant_config_digest = sha256(quant_config_evidence)

    round_no = str(args["round"])
    log_dir = work / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / f"round_{round_no}-quant.log"

    cmd = [
        "msmodelslim", "quant",
        "--model_path", str(args["model_path"]),
        "--save_path", str(save_path),
        "--device", str(args["device"]),
        "--model_type", str(args["model_type"]),
        "--config", str(config_path),
        "--trust_remote_code", str(bool(args.get("trust_remote_code", False))),
    ]
    if args.get("device_id") not in (None, ""):
        cmd.extend(["--device_id", str(args["device_id"])])
    timeout = int(args.get("timeout_sec", 7200))
    # 只对 msmodelslim 子进程摘掉可见集钉死：它按物理卡号执行；父进程 env 不动，
    # 后续评测/服务仍只用脊柱授权的卡。
    child_env = {k: v for k, v in os.environ.items() if k != "ASCEND_RT_VISIBLE_DEVICES"}

    rc = None
    timed_out = False
    started = time.time()
    with log.open("w", encoding="utf-8") as fh:
        fh.write("[quantize] command=" + " ".join(cmd) + "\n")
        fh.write(f"[quantize] start={time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        fh.flush()
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(work),
                stdout=fh,
                stderr=subprocess.STDOUT,
                text=True,
                env=child_env,
            )
            try:
                rc = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                proc.kill()
                rc = proc.wait()
        except FileNotFoundError:
            fh.write("[quantize] msmodelslim not found\n")
            rc = 127
        except Exception as exc:  # noqa: BLE001
            fh.write(f"[quantize] launch error: {exc}\n")
            rc = 1
        fh.write(f"\n[quantize] elapsed={time.time() - started:.1f}s\n")
        fh.write(f"[quantize] exit_code={rc}\n")
        fh.flush()

    text = log.read_text(encoding="utf-8", errors="replace")
    code, err_type, message = parse_log(text)

    state_failure = None
    source = None
    if timed_out:
        state_failure = "transient"
        source = {"kind": "script", "code": "timeout", "message": f"timeout after {timeout}s"}
    elif rc is not None and rc < 0:
        state_failure = "interrupted"
        source = {"kind": "script", "code": "signal", "message": f"returncode={rc}"}
    elif re.search(r"out of memory|outofmemoryerror|\boom\b|memory allocation failed|"
                   r"cannot allocate memory|not enough memory|insufficient memory|"
                   r"failed to allocate|hbm (?:is )?(?:full|exhausted)|killed", text, re.I):
        state_failure = "resource_exhausted"
        source = {"kind": "msmodelslim", "code": "oom", "message": "OOM pattern in log"}
    elif rc != 0:
        state_failure = map_code(code)
        source = {"kind": "msmodelslim", "code": code, "type": err_type, "message": message, "log_path": str(log.relative_to(work))}
    else:
        source = {"kind": "script", "code": "exit_0", "message": "ok"}

    files = []
    if save_path.is_dir():
        for p in sorted(save_path.rglob("*")):
            if p.is_file():
                files.append({"path": str(p.relative_to(save_path)), "size": p.stat().st_size})
    if rc == 0 and not files:
        state_failure = "transient"
        source = {"kind": "gate", "code": "artifact_invalid", "message": "exit 0 but no artifacts"}

    def rel_or_abs(path: Path) -> str:
        try:
            return str(path.relative_to(work))
        except ValueError:
            return str(path)

    evidence = []
    for p in (quant_config_evidence, log):
        if p.is_file():
            evidence.append({"path": str(p.relative_to(work)), "sha256": sha256(p)})

    obs = {
        "status": "ok" if state_failure is None else "failed",
        "state_failure": state_failure,
        "source": source,
        "quant_config_digest": quant_config_digest,
        "log_path": str(log.relative_to(work)),
        "quantized_path": rel_or_abs(save_path),
        "round": args["round"],
        "exit_code": rc,
        "file_count": len(files),
        "total_bytes": sum(f["size"] for f in files),
        "evidence": evidence,
    }
    manifest = {
        "round": args["round"],
        "quantized_path": rel_or_abs(save_path),
        "quant_config_path": str(config_path.relative_to(work)) if config_path.is_relative_to(work) else str(config_path),
        "quant_config_sha256": quant_config_digest,
        "log_path": str(log.relative_to(work)),
        "exit_code": rc,
        "file_count": len(files),
        "total_bytes": obs["total_bytes"],
    }
    round_dir = work / f"round_{round_no}"
    round_dir.mkdir(parents=True, exist_ok=True)
    (round_dir / "quant_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(obs, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
