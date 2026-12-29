#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""UNPACK gate: verify the agent-provided layout map against shape evidence.

`unpack_verify.json` carries:
  - `original_shapes_path` / `loaded_shapes_path`: JSON objects mapping every
    key to its full shape `[dim, ...]`.
  - `layout_map`: each entry declares one packed source pattern and its
    unpacked target pattern, plus `targets_per_expert` and a human-readable
    `note`.
  - `non_expert_3d` (optional): regexes for legitimate 3D tensors that are not
    unpacked expert weights (for example attention conv1d weights).

The gate compiles the agent's regexes, matches them with fullmatch, and checks:
source ndim >= 3, target ndim <= 2, layer/expert coverage, contiguous experts,
expert count, per-layer shape volume, and 3D coverage. It never loads weights.
"""

import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _gate_utils import resolve_path, resolve_verify, resolve_workdir  # noqa: E402


def _load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _parse_shapes(data, label):
    if not isinstance(data, dict):
        raise ValueError("{} must be a JSON object mapping key to [dim, ...]".format(label))
    out = {}
    for key, dims in data.items():
        if not isinstance(dims, (list, tuple)) or any(isinstance(d, bool) or not isinstance(d, int) for d in dims):
            raise ValueError("{} must map each key to [dim, ...]; bad shape for {!r}: {!r}".format(label, key, dims))
        out[key] = list(dims)
    return out


def _numel(dims):
    n = 1
    for d in dims:
        n *= d
    return n


def _compile_pattern(pattern, label):
    if not isinstance(pattern, str) or not pattern:
        raise ValueError("{} must be a non-empty regex string".format(label))
    try:
        return re.compile(pattern)
    except re.error as exc:
        raise ValueError("{} is not a valid regex: {}".format(label, exc))


def _parse_layout_map(verify):
    raw = verify.get("layout_map")
    if not isinstance(raw, list) or not raw:
        raise ValueError("layout_map must be a non-empty list")
    entries = []
    for i, item in enumerate(raw):
        label = "layout_map[{}]".format(i)
        if not isinstance(item, dict):
            raise ValueError("{} must be an object".format(label))
        source = _compile_pattern(item.get("source"), label + ".source")
        target = _compile_pattern(item.get("target"), label + ".target")
        if "layer" not in source.groupindex:
            raise ValueError("{}.source must define a named group (?P<layer>...)".format(label))
        if "layer" not in target.groupindex or "expert" not in target.groupindex:
            raise ValueError("{}.target must define named groups (?P<layer>...) and (?P<expert>...)".format(label))
        tpe = item.get("targets_per_expert")
        if isinstance(tpe, bool) or not isinstance(tpe, int) or tpe < 1:
            raise ValueError("{}.targets_per_expert must be a positive integer".format(label))
        entries.append(
            {
                "label": label,
                "source": source,
                "target": target,
                "targets_per_expert": tpe,
            }
        )
    return entries


def _parse_non_expert(raw):
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("non_expert_3d must be a list of regex strings")
    out = []
    for i, item in enumerate(raw):
        out.append((i, _compile_pattern(item, "non_expert_3d[{}]".format(i))))
    return out


def _validate_layout(entries, orig, loaded):
    problems = []
    source_keys = set()
    target_keys = set()
    layers_verified = 0
    for entry in entries:
        label = entry["label"]
        src_by_layer = {}
        for key, dims in orig.items():
            m = entry["source"].fullmatch(key)
            if not m:
                continue
            layer = m.group("layer")
            if len(dims) < 3:
                problems.append("{} source matched non-3D key {} (ndim={})".format(label, key, len(dims)))
                continue
            if layer in src_by_layer:
                problems.append(
                    "{} source matched multiple tensors for layer {}; "
                    "one entry should map one source tensor per layer".format(label, layer)
                )
                continue
            src_by_layer[layer] = (key, dims)
            source_keys.add(key)
        if not src_by_layer:
            problems.append("{} source pattern matched no 3D keys in original_shapes".format(label))
            continue

        tgt_by_layer = {}
        for key, dims in loaded.items():
            m = entry["target"].fullmatch(key)
            if not m:
                continue
            layer = m.group("layer")
            expert_raw = m.group("expert")
            if not expert_raw.isdigit():
                problems.append("{} target matched non-numeric expert {!r} in key {}".format(label, expert_raw, key))
                continue
            if len(dims) > 2:
                problems.append("{} target is still {}-D: {} shape={}".format(label, len(dims), key, dims))
                continue
            tgt_by_layer.setdefault(layer, []).append({"expert": int(expert_raw), "key": key, "dims": dims})
            target_keys.add(key)

        for layer in sorted(set(tgt_by_layer) - set(src_by_layer)):
            problems.append("{} target matched layer {} with no source layer".format(label, layer))
        for layer in sorted(src_by_layer):
            source_key, source_dims = src_by_layer[layer]
            items = tgt_by_layer.get(layer)
            if not items:
                problems.append(
                    "{} no target keys found for source layer {} (source {})".format(label, layer, source_key)
                )
                continue
            experts = {}
            for it in items:
                experts.setdefault(it["expert"], []).append(it)
            expected_experts = source_dims[0]
            if expected_experts <= 0:
                problems.append(
                    "{} source layer {} has invalid expert count {} in shape {}".format(
                        label, layer, expected_experts, source_dims
                    )
                )
                continue
            found = sorted(experts)
            if found != list(range(expected_experts)):
                problems.append(
                    "{} layer {} experts are {} but expected 0..{}".format(
                        label, layer, found[:4], expected_experts - 1
                    )
                )
            for expert, expert_items in sorted(experts.items()):
                if len(expert_items) != entry["targets_per_expert"]:
                    problems.append(
                        "{} layer {} expert {} has {} target tensor(s), expected {}".format(
                            label, layer, expert, len(expert_items), entry["targets_per_expert"]
                        )
                    )
            source_numel = _numel(source_dims)
            target_numel = sum(_numel(it["dims"]) for it in items)
            if source_numel != target_numel:
                problems.append(
                    "{} layer {} shape volume mismatch: source {} numel={}, target numel={}".format(
                        label, layer, source_dims, source_numel, target_numel
                    )
                )
            layers_verified += 1
    return problems, {
        "layout_entries": len(entries),
        "layers_verified": layers_verified,
        "source_keys": source_keys,
        "target_keys": target_keys,
    }


def _coverage(orig, loaded, non_expert, mapped_sources):
    problems = []
    non_expert_keys = set()
    for idx, pat in non_expert:
        for key, dims in orig.items():
            if pat.fullmatch(key):
                if len(dims) < 3:
                    problems.append(
                        "non_expert_3d[{}] matched non-3D original key {} (ndim={})".format(idx, key, len(dims))
                    )
                else:
                    non_expert_keys.add(key)
    overlap = mapped_sources & non_expert_keys
    if overlap:
        problems.append("keys both mapped and declared non_expert_3d: {}".format(sorted(overlap)[:2]))
    orig_3d = {k for k, d in orig.items() if len(d) >= 3}
    uncovered = orig_3d - mapped_sources - non_expert_keys
    if uncovered:
        problems.append("uncovered 3D original keys ({}): e.g. {}".format(len(uncovered), sorted(uncovered)[:3]))
    loaded_expert_3d = sorted(k for k, d in loaded.items() if ".experts." in k and len(d) >= 3)
    if loaded_expert_3d:
        problems.append(
            "loaded shapes still have 3D keys under .experts. ({}): e.g. {}".format(
                len(loaded_expert_3d), loaded_expert_3d[:3]
            )
        )
    return problems, {
        "orig_3d": len(orig_3d),
        "non_expert_3d": len(non_expert_keys),
        "uncovered_3d": len(uncovered),
        "loaded_expert_3d": len(loaded_expert_3d),
    }


def _resolve_relative(workdir, path):
    if workdir and path and not os.path.isabs(path):
        return os.path.join(workdir, path)
    return path


def main():
    payload = json.load(sys.stdin)
    gate_cfg = payload.get("gate") or {}
    mode = gate_cfg.get("mode", "")
    obs = payload.get("observation") or {}
    expected_status = "skipped" if mode == "skip" else "ok"
    got_status = obs.get("status")
    if got_status != expected_status:
        print(
            json.dumps(
                {
                    "pass": False,
                    "reason": "status mismatch: mode={}, expected={}, got={}".format(mode, expected_status, got_status),
                    "verdict": {"gate_pass": False, "mode": mode, "status": got_status},
                },
                ensure_ascii=False,
            )
        )
        return 0

    workdir = resolve_workdir(payload)
    try:
        verify_path = resolve_verify(obs, workdir, "unpack_verify_path", "unpack_verify.json")
        verify = _load_json(verify_path)
        if not isinstance(verify, dict):
            raise ValueError("unpack_verify.json must be a JSON object")
        orig_path = _resolve_relative(workdir, resolve_path(workdir, verify.get("original_shapes_path", "")))
        if not orig_path:
            raise ValueError("missing original_shapes_path")
        orig = _parse_shapes(_load_json(orig_path), "original_shapes")
        non_expert = _parse_non_expert(verify.get("non_expert_3d"))

        if mode == "skip":
            problems, cov = _coverage(orig, {}, non_expert, set())
            ok = not problems
            reason = "skip: orig_3d={}, non_expert_3d={}, uncovered_3d={}".format(
                cov["orig_3d"], cov["non_expert_3d"], cov["uncovered_3d"]
            )
            if problems:
                reason += "; " + "; ".join(problems[:4])
            verdict = {"mode": "skip", "gate_pass": ok}
            verdict.update(cov)
            print(json.dumps({"pass": ok, "reason": reason, "verdict": verdict}, ensure_ascii=False))
            return 0

        loaded_path = _resolve_relative(workdir, resolve_path(workdir, verify.get("loaded_shapes_path", "")))
        if not loaded_path:
            raise ValueError("missing loaded_shapes_path")
        loaded = _parse_shapes(_load_json(loaded_path), "loaded_shapes")
        entries = _parse_layout_map(verify)
        layout_problems, stats = _validate_layout(entries, orig, loaded)
        cov_problems, cov = _coverage(orig, loaded, non_expert, stats["source_keys"])
        problems = layout_problems + cov_problems
        ok = not problems
        verdict = {
            "mode": "success",
            "gate_pass": ok,
            "layout_entries": stats["layout_entries"],
            "layers_verified": stats["layers_verified"],
            "source_keys": len(stats["source_keys"]),
            "target_keys": len(stats["target_keys"]),
        }
        verdict.update(cov)
        if ok:
            reason = (
                "proceed: entries={}, layers_verified={}, source_keys={}, target_keys={}, "
                "orig_3d={}, non_expert_3d={}, loaded_expert_3d=0"
            ).format(
                stats["layout_entries"],
                stats["layers_verified"],
                len(stats["source_keys"]),
                len(stats["target_keys"]),
                cov["orig_3d"],
                cov["non_expert_3d"],
            )
        else:
            reason = "layout inconsistency: " + "; ".join(problems[:6])
        print(json.dumps({"pass": ok, "reason": reason, "verdict": verdict}, ensure_ascii=False))
        return 0
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(
            json.dumps(
                {
                    "pass": False,
                    "reason": "cannot validate unpack evidence: {}".format(exc),
                    "verdict": {"gate_pass": False},
                },
                ensure_ascii=False,
            )
        )
        return 0


if __name__ == "__main__":
    sys.exit(main())
