#!/usr/bin/env python3
"""Read-only probe to execute INSIDE the user-selected target container.

This script does not select a host, claim devices, create a service or install
dependencies. Raw evidence is returned when a hardware parser cannot be certain.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import socket
import subprocess
import sys


def run(argv, timeout=25):
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, check=False)
        return {"code": result.returncode, "stdout": result.stdout, "stderr": result.stderr[-2000:]}
    except (OSError, subprocess.SubprocessError) as exc:
        return {"code": None, "stdout": "", "stderr": str(exc)}


def ports_free(ports):
    result = {}
    for port in ports:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.bind(("0.0.0.0", port))
            result[str(port)] = True
        except OSError:
            result[str(port)] = False
    return result


def parse_cards(text):
    """Only accept npu-smi's multi-line table with explicit NPU IDs and HBM use.

    No fixed 64GB capacity. Unknown layouts produce no available cards, rather
    than inventing IDs from row numbers or interpreting host memory as HBM.
    """
    cards, current = [], None
    for line in text.splitlines():
        head = re.match(r"\s*\|\s*(\d+)\s+(\d*9\d\w*|Ascend\S*)\b", line, re.I)
        if head:
            current = {"id": int(head[1]), "model": head[2]}
            continue
        if current and re.search(r"[0-9A-F]{4}:[0-9A-F]{2}:[0-9A-F]{2}\.[0-9A-F]", line, re.I):
            ratios = re.findall(r"(\d+)\s*/\s*(\d+)", line)
            if ratios:
                used, total = map(int, ratios[-1])
                if total >= 1024 and 0 <= used <= total:
                    cards.append({**current, "used_mib": used, "total_mib": total})
            current = None
    return cards


RUNTIME_CODE = r'''
import importlib.metadata, importlib.util, json, os, sys
out={'python':sys.executable,'realpath':os.path.realpath(sys.executable),'prefix':sys.prefix,'version':sys.version.split()[0],'modules':{},'errors':[]}
for name in ('vllm','vllm_ascend','torch_npu','ais_bench','mmengine','transformers','jsonschema'):
 try:
  spec=importlib.util.find_spec(name)
  if spec is None:
   out['errors'].append(name+': module not found')
   continue
  try: version=importlib.metadata.version(name)
  except importlib.metadata.PackageNotFoundError: version='unknown'
  out['modules'][name]={'origin':spec.origin,'version':version}
 except Exception as e: out['errors'].append(name+': '+str(e))
out['editable']={}
for dist in importlib.metadata.distributions():
 if dist.metadata.get('Name','').replace('-','_') in ('vllm','vllm_ascend'):
  direct=dist.read_text('direct_url.json')
  if direct: out['editable'][dist.metadata['Name']]=json.loads(direct)
print(json.dumps(out))
'''


def candidates(explicit):
    paths = list(explicit)
    if os.environ.get("VIRTUAL_ENV"):
        paths.append(str(Path(os.environ["VIRTUAL_ENV"]) / "bin/python"))
    for name in ("vllm", "ais_bench", "python3", "python"):
        found = shutil.which(name)
        if not found:
            continue
        if name.startswith("python"):
            paths.append(found)
        else:
            paths += [str(Path(found).with_name("python")), str(Path(found).with_name("python3"))]
            try:
                first = Path(found).read_text(encoding="utf-8").splitlines()[0]
                if first.startswith("#!/") and "env " not in first:
                    paths.append(shlex.split(first[2:])[0])
            except (OSError, UnicodeError, IndexError, ValueError):
                pass
    return list(dict.fromkeys(p for p in paths if Path(p).is_file()))


def probe(args):
    model = Path(args.model_path)
    gpqa = Path(args.gpqa_dir) / "gpqa_diamond.csv" if args.gpqa_dir else None
    info = {"captured_at": datetime.datetime.now(datetime.timezone.utc).isoformat(), "hostname": socket.gethostname(), "model_path": str(model), "model_readable": model.is_dir() and os.access(model, os.R_OK), "gpqa_dir": args.gpqa_dir, "gpqa_rows": None, "errors": [], "runtime_candidates": []}
    try:
        model.lstat()
        info["model_path_missing"] = False
    except FileNotFoundError:
        info["model_path_missing"] = True
    except OSError as exc:
        info["errors"].append("model path: " + str(exc))
    try:
        config = json.loads((model / "config.json").read_text(encoding="utf-8"))
        info["model_config"] = config
        text_config = config.get("text_config") or config
        info["model_context_limit"] = text_config.get("max_position_embeddings") or text_config.get("seq_length")
        info["weight_precision"] = config.get("quantization_config") or text_config.get("quantization_config") or text_config.get("torch_dtype") or text_config.get("dtype")
        index_files = list(model.glob("*.index.json"))
        shards = set()
        for index in index_files:
            shards.update(json.loads(index.read_text(encoding="utf-8")).get("weight_map", {}).values())
        info["weights_complete"] = bool(shards) and all((model / name).is_file() and (model / name).stat().st_size > 0 for name in shards)
        if not index_files:
            info["weights_complete"] = any(p.stat().st_size > 0 for pattern in ("*.safetensors", "pytorch_model*.bin") for p in model.glob(pattern))
        weight_files = [model / name for name in sorted(shards)] if shards else sorted([*model.glob("*.safetensors"), *model.glob("pytorch_model*.bin")])
        info["weight_bytes"] = sum(p.stat().st_size for p in weight_files if p.is_file())
        manifest = {p.name: p.stat().st_size for p in weight_files if p.is_file()}
        manifest["config_sha256"] = hashlib.sha256((model / "config.json").read_bytes()).hexdigest()
        info["structural_model_fingerprint"] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        # Structural equality is useful evidence, but does not prove weight bytes
        # match. The caller must verify a trusted digest manifest/shared mount.
        info["weight_identity_verified"] = False
    except (OSError, ValueError) as exc:
        info["errors"].append("model: " + str(exc))
    tokenizer = Path(args.tokenizer_path) if args.tokenizer_path else model
    info["tokenizer_path"] = str(tokenizer)
    info.update(tokenizer_readable=False, tokenizer_fingerprint=None, tokenizer_assets=[])
    try:
        patterns = ("tokenizer*", "vocab.*", "merges.txt", "special_tokens_map.json", "chat_template*", "*.tiktoken")
        assets = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                  for pattern in patterns for p in tokenizer.glob(pattern) if p.is_file()}
        info["tokenizer_assets"] = sorted(assets)
        if assets:
            info["tokenizer_readable"] = any(
                name in {"tokenizer.json", "tokenizer.model", "vocab.json", "vocab.txt"} or name.endswith(".tiktoken")
                for name in assets
            )
            info["tokenizer_fingerprint"] = hashlib.sha256(json.dumps(assets, sort_keys=True).encode()).hexdigest()
    except OSError as exc:
        info["errors"].append("tokenizer: " + str(exc))
    info["trust_remote_code_required"] = None
    try:
        tokenizer_config = json.loads(
            (tokenizer / "tokenizer_config.json").read_text(encoding="utf-8")
        )
        model_config = info.get("model_config") or {}
        info["trust_remote_code_required"] = any(
            isinstance(config.get("auto_map"), dict) and config.get("auto_map")
            for config in (tokenizer_config, model_config)
            if isinstance(config, dict)
        )
    except (OSError, UnicodeError, ValueError, TypeError):
        pass
    info["chat_template_available"] = None
    try:
        config_path = tokenizer / "tokenizer_config.json"
        data = None
        config_readable = False
        if config_path.is_file():
            try:
                data = json.loads(config_path.read_text(encoding="utf-8"))
                config_readable = isinstance(data, dict)
            except (OSError, ValueError, TypeError):
                data = None
        if isinstance(data, dict):
            template = data.get("chat_template")
            if isinstance(template, str) and template.strip():
                info["chat_template_available"] = True
            elif isinstance(template, (list, dict)) and template:
                info["chat_template_available"] = True
        if info["chat_template_available"] is None:
            for name in ("chat_template.jinja", "chat_template.json"):
                path = tokenizer / name
                try:
                    if path.is_file() and path.stat().st_size > 0:
                        info["chat_template_available"] = True
                        break
                except OSError:
                    continue
        if info["chat_template_available"] is None and config_readable:
            info["chat_template_available"] = False
    except (OSError, ValueError, TypeError):
        info["chat_template_available"] = None
    if gpqa:
        try:
            with gpqa.open(encoding="utf-8-sig", newline="") as stream:
                info["gpqa_rows"] = sum(1 for _ in csv.DictReader(stream))
        except OSError as exc:
            info["errors"].append("gpqa: " + str(exc))
    info["npu_smi"] = run(["npu-smi", "info"])
    info["deploy_eval_v2"] = shutil.which("deploy-eval-v2")
    info["npu_list"] = run(["npu-smi", "info", "-l"])
    info["cards"] = parse_cards(info["npu_smi"]["stdout"])
    info["visible_devices"] = {k: os.environ.get(k) for k in ("ASCEND_RT_VISIBLE_DEVICES", "NPU_VISIBLE_DEVICES")}
    info["ports_available"] = ports_free(args.port)
    info["network"] = run(["ip", "-j", "addr"])
    if args.peer_ip:
        # Peer is an argv value, never a shell fragment.
        info["peer_route"] = run(["ip", "-j", "route", "get", args.peer_ip])
    for python in candidates(args.python_candidate):
        result = run([python, "-c", RUNTIME_CODE], timeout=10)
        entry = {"candidate": python, "verified": False, "probe": result}
        try:
            runtime = json.loads(result["stdout"].strip().splitlines()[-1])
            cli = Path(python).with_name("ais_bench")
            shebang = cli.read_text(encoding="utf-8").splitlines()[0] if cli.is_file() else ""
            interpreter = shlex.split(shebang[2:]) if shebang.startswith("#!/") else []
            bound = bool(interpreter) and os.path.realpath(interpreter[0]) == runtime["realpath"]
            if bound:
                bound = Path(interpreter[0]).parent == Path(python).parent
            version = tuple(map(int, runtime["version"].split(".")[:2]))
            entry.update(runtime=runtime, cli=str(cli), cli_owned=bound, metadata_available=result["code"] == 0 and not runtime["errors"] and os.access(cli, os.X_OK) and bound and (3, 10) <= version <= (3, 12))
        except (ValueError, KeyError, IndexError, OSError) as exc:
            entry["error"] = str(exc)
        info["runtime_candidates"].append(entry)
    # These are intentionally not set true: the caller must compare control
    # and selected target runtimes, obtain device grants and bind target identity.
    info["runtime_verified"] = False
    info["resource_verified"] = False
    info["limitations"] = ["Bind host/container identity and verify control/runtime separation before using facts.", "Ports are point-in-time checks, not reservations. No device grant or memory-fit claim was made."]
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--gpqa-dir")
    parser.add_argument("--tokenizer-path", help="Effective AISBench tokenizer directory, when separate from model")
    parser.add_argument("--python-candidate", action="append", default=[])
    parser.add_argument("--port", type=int, action="append", default=[])
    parser.add_argument("--peer-ip")
    args = parser.parse_args()
    if any(not 1 <= p <= 65535 for p in args.port):
        parser.error("ports must be in 1..65535")
    print(json.dumps(probe(args), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
