"""CLI helpers for configuration preparation only."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import yaml

from .config import build, digest, inspect, leaves
from .contract import field_issues, migrate


class UniqueLoader(yaml.SafeLoader):
    pass


def _mapping(loader, node, deep=False):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in result:
            raise ValueError(f"duplicate YAML key: {key}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def read(path):
    return load_mapping(Path(path).read_bytes())


def load_mapping(data):
    value = yaml.load(data.decode("utf-8"), Loader=UniqueLoader)
    if not isinstance(value, dict):
        raise ValueError("input must be a mapping")
    # Reject nonfinite JSON numbers and arbitrary YAML scalar types before hashing.
    json.dumps(value, allow_nan=False)
    return value


def put(path, value):
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    atomic(path, text)


def atomic(path, text, *, exclusive=False):
    path = Path(path)
    if path.is_symlink() or any(parent.is_symlink() for parent in path.parents):
        raise ValueError("output path must not contain symlinks")
    if exclusive:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
    else:
        temp = path.with_name(path.name + ".tmp")
        with temp.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
        os.replace(temp, path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def review(result, yaml_hash, intent):
    groups = {"模型与环境": [], "模型部署": [], "AISBench": [], "调优控制": []}
    hidden = {"aisbench.perf.seed", "aisbench.perf.temperature", "aisbench.perf.request_rate"}

    def cell(value):
        return json.dumps(value, ensure_ascii=False).replace("|", "&#124;").replace("<", "&lt;").replace("\n", " ")

    for key, value in leaves(result["config"]):
        source = result["sources"].get(key, {})
        if key in hidden and source.get("source") == "default":
            continue
        group = "AISBench" if key.startswith("aisbench.") else "调优控制" if key.startswith(("kernel.", "optix.", "knowledge.", "round_budget.", "time_budget.", "token_budget.")) else "模型部署" if key.startswith(("serve_args.", "deployment.", "extra_serve_args", "npu_devices", "tensor_parallel_size", "port")) else "模型与环境"
        # JSON strings rendered as text; pipes/newlines cannot corrupt the table.
        if key in {"deployment.nodes", "deployment.services"} and isinstance(value, list) and all(
            isinstance(item, dict) and "id" in item for item in value
        ):
            for item in value:
                for field, v in item.items():
                    if key == "deployment.nodes" and field not in {"host", "container", "model_path", "cards", "runtime_device_ids", "ports"}:
                        continue
                    groups[group].append(f"| `{key}[{item['id']}].{field}` | {cell(v)} | {source.get('source', 'derived')} | 详见配置来源文件 |")
        else:
            groups[group].append(f"| `{key}` | {cell(value)} | {source.get('source', 'derived')} | {cell(source.get('basis', ''))} |")
    lines = ["# YAML 配置确认", "", f"状态：{result['status']}", f"草稿 SHA256：`{yaml_hash}`", "", "仅生成 YAML，没有启动模型、验证精度或测量稳态。", ""]
    targets = intent.get("targets")
    first = targets[0] if isinstance(targets, list) and targets and isinstance(targets[0], dict) else {}
    control = intent.get("control_node") or first.get("id")
    lines += ["## 用户选定目标", "", "| 拓扑 | 控制端 | 节点、容器与权重 |", "|---|---|---|",
              f"| {cell(intent.get('topology'))} | {cell(control)} | {cell(targets)} |", ""]
    for name, rows in groups.items():
        lines += [f"## {name}", "", "| 字段 | 值 | 来源 | 依据 |", "|---|---|---|---|", *rows, ""]
    lines += ["预算未提供时不设全局上限；其余普通默认项请查看完整 YAML 和 config_sources.json。", ""]
    for name in ("errors", "missing", "limitations"):
        lines += [f"## {name}", "", *[f"- {item}" for item in result[name]], ""]
    return "\n".join(lines)


def build_files(intent, directory):
    directory = Path(directory)
    if directory.is_symlink() or any(p.is_symlink() for p in directory.parents):
        raise ValueError("output directory must not contain symlinks")
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "e2e_config.yaml").exists() or (directory / "confirmation.json").exists():
        raise ValueError("confirmed directory is immutable; choose a new output directory")
    result = build(intent)
    yaml_text = yaml.safe_dump(result["config"], allow_unicode=True, sort_keys=False)
    atomic(directory / "draft.yaml", yaml_text)
    yaml_hash = sha(directory / "draft.yaml")
    put(directory / "intent.json", intent)
    put(directory / "environment.json", intent.get("facts", {}))
    put(directory / "config_sources.json", result["sources"])
    validation = {k: v for k, v in result.items() if k not in {"config", "sources"}}
    validation["draft_sha256"] = yaml_hash
    put(directory / "validation.json", validation)
    atomic(directory / "review.md", review(result, yaml_hash, intent))
    return validation


def confirm(directory, expected_hash):
    directory = Path(directory)
    if directory.is_symlink() or any(p.is_symlink() for p in directory.parents):
        raise ValueError("confirmation path must not contain symlinks")
    for name in ("draft.yaml", "intent.json", "validation.json"):
        if (directory / name).is_symlink():
            raise ValueError("confirmation inputs must not be symlinks")
    validation = read(directory / "validation.json")
    draft_bytes = (directory / "draft.yaml").read_bytes()
    if validation.get("draft_sha256") != expected_hash or hashlib.sha256(draft_bytes).hexdigest() != expected_hash:
        raise ValueError("draft changed since review; rebuild and obtain confirmation again")
    intent = read(directory / "intent.json")
    result = build(intent)
    if result["status"] != "ready_for_review":
        reasons = "; ".join(result["errors"] + result["missing"])
        raise ValueError(f"configuration is blocked; rebuild: {reasons}")
    if digest(load_mapping(draft_bytes)) != digest(result["config"]):
        raise ValueError("configuration differs from current policy/intent; rebuild")
    if validation.get("intent_sha256") != digest(intent):
        raise ValueError("intent changed since review")
    # Hash binds the exact draft reviewed by the human. The skill calls this only
    # after explicit confirmation, never as part of build/timeout handling.
    if (directory / "confirmation.json").exists():
        raise ValueError("configuration already confirmed")
    atomic(directory / "e2e_config.yaml", draft_bytes.decode("utf-8"), exclusive=True)
    put(directory / "confirmation.json", {"yaml_sha256": expected_hash, "intent_sha256": digest(intent), "policy": "setup/1", "action": "saved_only"})
    return {"status": "saved", "config": str(directory / "e2e_config.yaml"), "sha256": expected_hash}


def main(argv=None):
    parser = argparse.ArgumentParser(description="MSAgent YAML preparation only; no deployment")
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("inspect", "build", "migrate"):
        p = sub.add_parser(action)
        p.add_argument("--input", required=True)
        if action in {"build", "migrate"}:
            p.add_argument("--output-dir", required=True)
    p = sub.add_parser("confirm")
    p.add_argument("--directory", required=True)
    p.add_argument("--sha256", required=True)
    args = parser.parse_args(argv)
    try:
        if args.action == "inspect":
            result = inspect(read(args.input))
        elif args.action == "build":
            result = build_files(read(args.input), args.output_dir)
        elif args.action == "confirm":
            result = confirm(args.directory, args.sha256)
        else:
            original = read(args.input)
            migrated, report = migrate(original)
            out = Path(args.output_dir)
            out.mkdir(parents=True, exist_ok=False)
            atomic(out / "migrated.draft.yaml", yaml.safe_dump(migrated, allow_unicode=True, sort_keys=False), exclusive=True)
            put(out / "migration.json", {"changes": report, "remaining_issues": field_issues(migrated), "note": "not execution-ready; rerun setup, no inferred workload and no automatic confirmation"})
            result = {"status": "migration_draft", "changes": len(report)}
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 2 if result.get("status") in {"needs_input"} else 0
    except (ValueError, TypeError, KeyError, OSError, yaml.YAMLError) as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
