# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# MindStudio is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------

"""Extract the actual RL train/rollout config and compare the two sides.

The preferred source is verl's structured Hydra output::

    <run_dir>/.hydra/config.yaml

When that file is unavailable, the script falls back to the config tree that
verl prints near the start of the training log::

    {'actor_rollout_ref': {'model': ..., 'actor': ..., 'rollout': ...}, ...}

The output keeps three flattened sections: ``model``, ``train`` (actor) and
``infer`` (rollout).  ``--source`` compares the actor and rollout sections; use
``--train-config``/``--infer-config`` to compare two explicit config files
(for example the JSON produced by ``param_align_provider_dump.py``).

Usage::

    python scripts/config_from_log.py --source /path/to/train.log --out report.json
    python scripts/config_from_log.py --train-config train.json --infer-config infer.json

Exit codes: ``0`` no value differences, ``1`` at least one DIFF, ``2`` parse
or input error.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover - PyYAML is normally available with msprobe
    yaml = None

_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_RAY_PREFIX = re.compile(r"\([\w-]+ pid=\d+\)\s*")
_CONFIG_START = "{'actor_rollout_ref'"


def _clean(text: str) -> str:
    text = _ANSI.sub("", text)
    return _RAY_PREFIX.sub("", text)


def _load_structured(path: Path):
    text = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix in {".yaml", ".yml"}:
        if yaml is None:
            raise RuntimeError("PyYAML is required to read YAML config")
        return yaml.safe_load(text)
    return json.loads(text)


def _all_runs(outputs: Path):
    runs = []
    if not outputs.is_dir():
        return runs
    for date_dir in sorted(outputs.iterdir()):
        if not date_dir.is_dir():
            continue
        for run_dir in sorted(date_dir.iterdir()):
            config = run_dir / ".hydra" / "config.yaml"
            if config.is_file():
                runs.append((str(date_dir.name), str(run_dir.name), config))
    return runs


def find_hydra_config(path: str | Path):
    """Return ``(config, source_path, ambiguous)`` or ``(None, None, False)``."""
    path = Path(path).expanduser().resolve()
    candidates = []
    ambiguous = False

    if path.is_file() and path.suffix in {".yaml", ".yml", ".json"}:
        try:
            payload = _load_structured(path)
            if isinstance(payload, dict) and "actor_rollout_ref" in payload:
                return payload, str(path), False
        except Exception:
            pass

    if path.is_dir():
        direct = path / ".hydra" / "config.yaml"
        if direct.is_file():
            candidates.append(direct)
        runs = _all_runs(path / "outputs")
        if runs:
            candidates.append(runs[-1][2])
    else:
        for base in [path.parent, path.parent.parent, path.parent.parent.parent]:
            runs = _all_runs(base / "outputs")
            if runs:
                candidates.append(runs[-1][2])
                ambiguous = len(runs) > 1
                break

    for candidate in candidates:
        try:
            payload = _load_structured(candidate)
        except Exception:
            continue
        if isinstance(payload, dict) and "actor_rollout_ref" in payload:
            return payload, str(candidate), ambiguous
    return None, None, False


def _extract_balanced(text: str, start: int) -> str | None:
    depth = 0
    quote = None
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if quote is not None:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
            continue
        if char in {"'", '"'}:
            quote = char
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None


def _salvage_literal(text: str):
    """Drop noisy lines near a syntax error until ``literal_eval`` succeeds."""
    lines = text.splitlines()
    for _ in range(40):
        try:
            return ast.literal_eval("\n".join(lines))
        except SyntaxError as exc:
            if not exc.lineno or exc.lineno - 1 >= len(lines):
                return None
            lines.pop(exc.lineno - 1)
        except (ValueError, MemoryError):
            return None
    return None


def parse_printed_config(text: str):
    """Parse the pprinted ``actor_rollout_ref`` dict from a training log."""
    text = _clean(text)
    start = text.find(_CONFIG_START)
    if start < 0:
        return None
    region = _extract_balanced(text, start)
    if region is None:
        return None
    try:
        payload = ast.literal_eval(region)
    except (SyntaxError, ValueError):
        payload = _salvage_literal(region)
    if isinstance(payload, dict) and "actor_rollout_ref" in payload:
        return payload
    return None


def flatten(config: dict, prefix: str = "") -> dict:
    """Flatten nested dicts into dotted keys; keep lists/scalars as leaves."""
    result = {}
    for key, value in config.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            if not value:
                result[name] = {}
            else:
                result.update(flatten(value, name))
        else:
            result[name] = value
    return result


def get_path(config: dict, dotted: str, default=None):
    current = config
    for part in dotted.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return default
    return current


def extract_sections(config: dict) -> dict:
    root = config.get("actor_rollout_ref", config)
    if not isinstance(root, dict):
        raise ValueError("actor_rollout_ref is not a mapping")
    model = root.get("model") or {}
    actor = root.get("actor") or {}
    rollout = root.get("rollout") or {}
    return {
        "model": flatten(model),
        "train": flatten(actor),
        "infer": flatten(rollout),
    }


def _values_equal(left, right) -> bool | None:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, str) and isinstance(right, str):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return left == right
    if isinstance(left, dict) or isinstance(right, dict):
        return None
    if left is None or right is None:
        return left is right
    return left == right


def compare_flat(
    train: dict,
    infer: dict,
    mapping: dict | None = None,
    strict: bool = False,
) -> dict:
    """Compare two flattened configs."""
    items = []
    if mapping:
        for index, spec in enumerate(mapping.get("items", []), 1):
            semantic = spec.get("semantic") or f"item{index}"
            train_key = spec.get("train")
            infer_key = spec.get("infer")
            left = train.get(train_key) if train_key in train else None
            right = infer.get(infer_key) if infer_key in infer else None
            if train_key not in train or infer_key not in infer:
                status = "MISSING_SIDE"
                detail = f"train_present={train_key in train} infer_present={infer_key in infer}"
            else:
                equal = _values_equal(left, right)
                if equal is None:
                    status, detail = "SKIP", "nested value"
                else:
                    status = "EXACT" if equal else "DIFF"
                    detail = f"{left!r} vs {right!r}"
            items.append(
                {
                    "id": f"P{index}",
                    "semantic": semantic,
                    "train": {"field": train_key, "value": left, "present": train_key in train},
                    "infer": {"field": infer_key, "value": right, "present": infer_key in infer},
                    "status": status,
                    "detail": detail,
                }
            )
    else:
        common = sorted(set(train) & set(infer))
        for index, key in enumerate(common, 1):
            equal = _values_equal(train[key], infer[key])
            if equal is None:
                status, detail = "SKIP", "nested value"
            else:
                status = "EXACT" if equal else "DIFF"
                detail = f"{train[key]!r} vs {infer[key]!r}"
            items.append(
                {
                    "id": f"A{index}",
                    "semantic": key,
                    "train": {"field": key, "value": train[key], "present": True},
                    "infer": {"field": key, "value": infer[key], "present": True},
                    "status": status,
                    "detail": detail,
                }
            )

    mismatch = [item["id"] for item in items if item["status"] == "DIFF"]
    missing_side = [item["id"] for item in items if item["status"] == "MISSING_SIDE"]
    failed = mismatch + (missing_side if strict else [])
    return {
        "mode": "mapping" if mapping else "intersection",
        "strict": strict,
        "items": items,
        "mismatch_points": mismatch,
        "missing_side_points": missing_side,
        "only_train": sorted(set(train) - set(infer)),
        "only_infer": sorted(set(infer) - set(train)),
        "summary": (f"{len(failed)} 个不一致点" if failed else "公共字段全部一致"),
        "passed": not failed,
    }


def render_markdown(report: dict) -> str:
    comparison = report["comparison"]
    lines = [
        "# RL 训推配置对比",
        "",
        f"- 配置来源: `{report.get('source') or report.get('config_source') or 'explicit'}`",
        f"- 比较模式: `{comparison['mode']}`",
        f"- 结果: **{'PASS' if comparison['passed'] else 'FAIL'}**",
        f"- 摘要: {comparison['summary']}",
        "",
        "| ID | 语义 | 训练侧 | 推理侧 | 状态 |",
        "|---|---|---|---|---|",
    ]
    for item in comparison["items"]:
        lines.append(
            "| {id} | {semantic} | {train} | {infer} | {status} |".format(
                id=item["id"],
                semantic=item["semantic"],
                train=item["train"]["value"],
                infer=item["infer"]["value"],
                status=item["status"],
            )
        )
    if comparison["only_train"]:
        lines += ["", "## 仅训练侧存在", ""] + [f"- `{key}`" for key in comparison["only_train"][:50]]
    if comparison["only_infer"]:
        lines += ["", "## 仅推理侧存在", ""] + [f"- `{key}`" for key in comparison["only_infer"][:50]]
    lines += [
        "",
        "## 怎么读",
        "",
        "- `DIFF`：两侧同语义字段值不同，优先确认哪一侧是实际生效值。",
        "- `MISSING_SIDE`：一侧没有该字段；默认只提示，`--strict` 时算失败。",
        "- `only_train` / `only_infer`：字段名不同不一定是错，先确认是否是同一语义的别名。",
        "- 该脚本只比配置值，不证明模型结构或权重一致；结构与权重继续用阶段 5 的 `param_align_check.py`。",
    ]
    return "\n".join(lines) + "\n"


def _load_mapping(path: str | None):
    if not path:
        return None
    payload = _load_structured(Path(path).expanduser().resolve())
    if not isinstance(payload, dict):
        raise ValueError("mapping must be a JSON/YAML object")
    return payload


def build_report(args) -> dict:
    if args.source:
        source = Path(args.source).expanduser().resolve()
        config, config_source, ambiguous = find_hydra_config(source)
        if config is None:
            text = source.read_text(encoding="utf-8", errors="replace") if source.is_file() else ""
            config = parse_printed_config(text)
            config_source = str(source) if config is not None else None
        if config is None:
            raise ValueError(f"cannot find actor_rollout_ref config in {source}")
        sections = extract_sections(config)
        comparison = compare_flat(
            sections["train"],
            sections["infer"],
            mapping=_load_mapping(args.mapping),
            strict=args.strict,
        )
        return {
            "schema": "rl-config-compare/v1",
            "source": str(source),
            "config_source": config_source,
            "ambiguous_run": ambiguous,
            "sections": sections,
            "comparison": comparison,
        }

    if not args.train_config or not args.infer_config:
        raise ValueError("provide --source or both --train-config and --infer-config")
    train_path = Path(args.train_config).expanduser().resolve()
    infer_path = Path(args.infer_config).expanduser().resolve()
    train = flatten(_load_structured(train_path))
    infer = flatten(_load_structured(infer_path))
    comparison = compare_flat(
        train,
        infer,
        mapping=_load_mapping(args.mapping),
        strict=args.strict,
    )
    return {
        "schema": "rl-config-compare/v1",
        "source": f"{train_path} vs {infer_path}",
        "config_source": None,
        "ambiguous_run": False,
        "sections": {"train": train, "infer": infer},
        "comparison": comparison,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", help="Hydra run dir, .hydra/config.yaml, or training log")
    parser.add_argument("--train-config", help="explicit training-side JSON/YAML")
    parser.add_argument("--infer-config", help="explicit inference-side JSON/YAML")
    parser.add_argument("--mapping", help="field mapping JSON/YAML with items[].semantic/train/infer")
    parser.add_argument("--strict", action="store_true", help="treat one-sided fields as failures")
    parser.add_argument("--out", default="config_compare_report.json")
    args = parser.parse_args(argv)

    try:
        report = build_report(args)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    out.with_suffix(".md").write_text(render_markdown(report), encoding="utf-8")
    print(f"report: {out}")
    print(f"markdown: {out.with_suffix('.md')}")
    print(report["comparison"]["summary"])
    return 0 if report["comparison"]["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
