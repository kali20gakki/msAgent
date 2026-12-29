#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Self-test for CALIB/UNPACK gates. Fully synthetic, no real weights needed.

CALIB only checks that original .weight keys are present (no value check), so
unpacking inside CALIB is allowed as long as original .weight keys remain.
UNPACK validates the agent-provided layout_map against full-shape evidence:
regex fullmatch, source ndim >= 3, target ndim <= 2, per-layer expert counts and
shape volumes, contiguous expert ids, and complete 3D coverage.

Run: python3 test_calib_unpack_split.py
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

GATES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "gates")
LAYERS = [0, 1]
EXPERTS = 8
HIDDEN = 16
INTER = 32


def layer_prefix(idx):
    return "model.language_model.layers.{}.mlp.experts".format(idx)


def orig_shapes():
    shapes = {"model.language_model.layers.{}.input_layernorm.weight".format(i): [HIDDEN] for i in LAYERS}
    for i in LAYERS:
        shapes[layer_prefix(i) + ".gate_up_proj"] = [EXPERTS, 2 * INTER, HIDDEN]
        shapes[layer_prefix(i) + ".down_proj"] = [EXPERTS, HIDDEN, INTER]
    return shapes


def unpacked_shapes(layers=None, per_layer=None, skip_proj=None):
    per_layer = per_layer or {}
    out = {"model.language_model.layers.{}.input_layernorm.weight".format(i): [HIDDEN] for i in LAYERS}
    for i in layers if layers is not None else LAYERS:
        n = per_layer.get(i, EXPERTS)
        for idx in range(n):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                if skip_proj and proj == skip_proj:
                    continue
                shape = [INTER, HIDDEN] if proj in ("gate_proj", "up_proj") else [HIDDEN, INTER]
                out["{}.{}.{}.weight".format(layer_prefix(i), idx, proj)] = shape
    return out


def default_layout_map():
    return [
        {
            "note": "gate_up_proj 按 expert 拆为 gate_proj 与 up_proj",
            "source": r"^model\.language_model\.layers\.(?P<layer>\d+)\.mlp\.experts\.gate_up_proj$",
            "target": r"^model\.language_model\.layers\.(?P<layer>\d+)\.mlp\.experts\.(?P<expert>\d+)\.(?:gate_proj|up_proj)\.weight$",
            "targets_per_expert": 2,
        },
        {
            "note": "down_proj 按 expert 拆为 down_proj",
            "source": r"^model\.language_model\.layers\.(?P<layer>\d+)\.mlp\.experts\.down_proj$",
            "target": r"^model\.language_model\.layers\.(?P<layer>\d+)\.mlp\.experts\.(?P<expert>\d+)\.down_proj\.weight$",
            "targets_per_expert": 1,
        },
    ]


def write_safetensors_dir(path, keys):
    import torch
    from safetensors.torch import save_file

    os.makedirs(path, exist_ok=True)
    save_file({k: torch.zeros(1) for k in sorted(keys)}, os.path.join(path, "model.safetensors"))


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


STATUS_OF = {"proceed": "ok", "skip": "skipped", "failed": "failed"}


def run_gate(script, gate_json, workdir, decision, evidence=None):
    with open(os.path.join(GATES, gate_json), encoding="utf-8") as f:
        gate = json.load(f)
    obs = {"status": STATUS_OF.get(decision, decision)}
    if evidence:
        obs["evidence"] = evidence
    payload = {
        "gate": gate,
        "observation": obs,
        "state": {
            "context": {
                "workdir": workdir,
                "model_type": "Synthetic-MoE",
                "model_path": "/nonexistent",
                "device_indices": [0],
            }
        },
    }
    proc = subprocess.run(
        [sys.executable, os.path.join(GATES, script)], input=json.dumps(payload), capture_output=True, text=True
    )
    for line in reversed(proc.stdout.strip().splitlines()):
        try:
            return json.loads(line)
        except ValueError:
            continue
    raise SystemExit("gate {} produced no JSON: {}{}".format(script, proc.stdout, proc.stderr))


def calib(tmp, name, export_keys, model_keys, tamper_export_keys=None):
    model_dir = os.path.join(tmp, "model_" + name)
    if not os.path.isdir(model_dir):
        write_safetensors_dir(model_dir, model_keys)
    export_dir = os.path.join(tmp, "export_" + name)
    if not os.path.isdir(export_dir):
        write_safetensors_dir(export_dir, export_keys)
    work = os.path.join(tmp, "work_calib_" + name)
    os.makedirs(work, exist_ok=True)
    verify_path = os.path.join(work, "calib_verify.json")
    with open(verify_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_type": "Synthetic-MoE",
                "model_path": model_dir,
                "export_path": export_dir,
                "fallback_quant_exit_code": 0,
                "apiversion": "modelslim_v1",
            },
            f,
        )
    evidence = [{"path": "calib_verify.json", "sha256": sha256_of(verify_path)}]
    if tamper_export_keys is not None:
        tampered = os.path.join(tmp, "export_tampered_" + name)
        write_safetensors_dir(tampered, tamper_export_keys)
        with open(verify_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "model_type": "Synthetic-MoE",
                    "model_path": model_dir,
                    "export_path": tampered,
                    "fallback_quant_exit_code": 0,
                    "apiversion": "modelslim_v1",
                },
                f,
            )
    return run_gate("calib_route.py", "calib_ok.json", work, "proceed", evidence)


def unpack(tmp, name, orig, loaded, decision="proceed", gate_json="unpack_ok.json", layout_map=None, non_expert=None):
    work = os.path.join(tmp, "work_unpack_" + name)
    os.makedirs(work, exist_ok=True)
    with open(os.path.join(work, "original_shapes.json"), "w", encoding="utf-8") as f:
        json.dump(orig, f)
    verify = {
        "model_type": "Synthetic-MoE",
        "model_path": "/nonexistent",
        "original_shapes_path": "original_shapes.json",
    }
    if loaded is not None:
        with open(os.path.join(work, "loaded_shapes.json"), "w", encoding="utf-8") as f:
            json.dump(loaded, f)
        verify["loaded_shapes_path"] = "loaded_shapes.json"
    if decision != "skip":
        verify["layout_map"] = layout_map if layout_map is not None else default_layout_map()
    if non_expert is not None:
        verify["non_expert_3d"] = non_expert
    with open(os.path.join(work, "unpack_verify.json"), "w", encoding="utf-8") as f:
        json.dump(verify, f)
    return run_gate("unpack_route.py", gate_json, work, decision)


def main():
    tmp = tempfile.mkdtemp(prefix="gate-split-")
    orig = orig_shapes()
    orig_keys = {k: 3 for k in orig}
    packed_keys = {k for k in orig if k.endswith("gate_up_proj") or k.endswith("down_proj")}
    dense_keys = {k for k in orig_keys if k not in packed_keys}
    full_unpacked = set(unpacked_shapes())

    mixed_export = set(full_unpacked)
    for idx in range(EXPERTS):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            mixed_export.discard("{}.{}.{}.weight".format(layer_prefix(1), idx, proj))
    mixed_export.add(layer_prefix(1) + ".gate_up_proj")
    mixed_export.add(layer_prefix(1) + ".down_proj")

    repacked_loaded = {k: v for k, v in unpacked_shapes().items() if not k.startswith(layer_prefix(0))}
    repacked_loaded[layer_prefix(0) + ".gate_up_proj"] = [EXPERTS, 2 * INTER, HIDDEN]
    repacked_loaded[layer_prefix(0) + ".down_proj"] = [EXPERTS, HIDDEN, INTER]

    legacy_orig = {k: (3 if k in packed_keys else 1) for k in orig}
    legacy_loaded = {k: len(v) for k, v in unpacked_shapes().items()}

    extra_orig = dict(orig)
    extra_orig["model.unmapped.3d.weight"] = [4, 8, 8]

    conv1d_orig = {
        "model.language_model.layers.0.linear_attn.conv1d.weight": [8192, 1, 4],
        "model.language_model.layers.0.self_attn.q_proj.weight": [2048, 2048],
    }

    cases = [
        ("CALIB A  no unpack (keys identical)", lambda: calib(tmp, "A", set(orig_keys), orig_keys), True),
        (
            "CALIB B  full unpack inside CALIB (all original .weight keys present)",
            lambda: calib(tmp, "B", full_unpacked, orig_keys),
            True,
        ),
        (
            "CALIB C  layer1 packed + layer0 unpacked (all original .weight keys present)",
            lambda: calib(tmp, "C", mixed_export, orig_keys),
            True,
        ),
        (
            "CALIB D  missing original .weight key",
            lambda: calib(
                tmp,
                "D",
                {k for k in orig_keys if k != "model.language_model.layers.0.input_layernorm.weight"},
                orig_keys,
            ),
            False,
        ),
        (
            "CALIB E  missing non-.weight scale key accepted",
            lambda: calib(
                tmp,
                "E",
                set(orig_keys),
                dict(orig_keys, **{"model.language_model.layers.0.input_layernorm.weight_scale_inv": 1}),
            ),
            True,
        ),
        (
            "CALIB F  extra export .weight key accepted",
            lambda: calib(tmp, "F", set(orig_keys) | {"model.extra.weight"}, orig_keys),
            True,
        ),
        ("UNPACK B  clean unpack", lambda: unpack(tmp, "B", orig, unpacked_shapes()), True),
        ("UNPACK C  one layer left packed", lambda: unpack(tmp, "C", orig, repacked_loaded), False),
        (
            "UNPACK D  layer0 half experts, layer1 full",
            lambda: unpack(tmp, "D", orig, unpacked_shapes(per_layer={0: EXPERTS // 2})),
            False,
        ),
        (
            "UNPACK E  up_proj missing on all layers",
            lambda: unpack(tmp, "E", orig, unpacked_shapes(skip_proj="up_proj")),
            False,
        ),
        (
            "UNPACK F  only layer0 unpacked (layer1 missing from loaded)",
            lambda: unpack(tmp, "F", orig, unpacked_shapes(layers=[0])),
            False,
        ),
        (
            "UNPACK H  only layer0 checked, 4 of 8 experts",
            lambda: unpack(tmp, "H", orig, unpacked_shapes(layers=[0], per_layer={0: EXPERTS // 2})),
            False,
        ),
        ("UNPACK I  legacy {key: ndim} shapes rejected", lambda: unpack(tmp, "I", legacy_orig, legacy_loaded), False),
        ("UNPACK J  uncovered non-expert 3D key", lambda: unpack(tmp, "J", extra_orig, unpacked_shapes()), False),
        (
            "UNPACK K  conv1d-only skip with non_expert_3d",
            lambda: unpack(
                tmp,
                "K",
                conv1d_orig,
                None,
                decision="skip",
                gate_json="unpack_skip.json",
                non_expert=[r"^model\.language_model\.layers\.\d+\.linear_attn\.conv1d\.weight$"],
            ),
            True,
        ),
        (
            "UNPACK L  packed 3D cannot skip",
            lambda: unpack(tmp, "L", orig, None, decision="skip", gate_json="unpack_skip.json"),
            False,
        ),
        (
            "UNPACK G  dense model skip",
            lambda: unpack(tmp, "G", {k: [1] for k in dense_keys}, None, decision="skip", gate_json="unpack_skip.json"),
            True,
        ),
    ]

    failed = 0
    print("{:<56} {:<8} {:<8} {}".format("case", "expect", "actual", "reason"))
    for name, fn, expected in cases:
        res = fn()
        actual = bool(res.get("pass"))
        ok = actual == expected
        failed += 0 if ok else 1
        print(
            "{:<56} {:<8} {:<8} {} {}".format(
                name, str(expected), str(actual), "ok  " if ok else "FAIL", str(res.get("reason", ""))[:130]
            )
        )
    shutil.rmtree(tmp, ignore_errors=True)
    print("\n{}/{} passed".format(len(cases) - failed, len(cases)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
