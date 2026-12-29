#!/usr/bin/env python3
"""Static validation of the QuaRot interface of an installed Adapter.

Creates the Adapter through the plugin factory (configuration and tokenizer only;
no weights are read) and checks one thing:

* the class implements ``QuaRotInterface`` (``isinstance``);
* (optional) it is the same file as the source-tree implementation.

Method presence/behaviour and mapping contents are NOT validated here: a missing
or stub ``get_ln_fuse_map`` / ``get_bake_names`` / ``get_rotate_map`` fails at
capture time, and wrong mappings surface in the two-pass logits comparison —
see ``references/rotate/validation.md``.

Usage:

    python references/rotate/scripts/validate_rotate_interfaces.py \
        --model-type <entry point> --model-path <checkpoint> \
        --output-dir <workdir> [--source-root <msmodelslim_checkout>]

Writes ``interface_validation.QuaRotInterface.json``; exits 1 when ``passed`` is false.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path
from typing import Any

INTERFACE_NAME = "QuaRotInterface"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_source_install(source_root: Path, module_name: str, installed_file: Path) -> dict[str, Any]:
    """Prove the imported Adapter matches its source-tree implementation."""
    root = source_root.expanduser().resolve()
    installed = installed_file.expanduser().resolve()
    errors = []
    if not module_name.startswith("msmodelslim."):
        errors.append("Adapter module is outside msmodelslim")
    if any(part in ("site-packages", "dist-packages") for part in root.parts):
        errors.append("source root must not be a Python installation directory")
    source = root.joinpath(*module_name.split(".")).with_suffix(".py")
    if not source.is_file():
        errors.append(f"Adapter source file is missing: {source}")
    if not installed.is_file():
        errors.append(f"installed Adapter file is missing: {installed}")
    if not errors and _sha256_file(source) != _sha256_file(installed):
        errors.append("installed Adapter differs from the source-tree file; reinstall msModelSlim")
    return {
        "source_path": str(source),
        "installed_adapter_path": str(installed),
        "source_matches_installed": not errors,
        "errors": errors,
    }


def _source_check(source_root: Path | None, adapter: Any) -> dict[str, Any] | None:
    if source_root is None:
        return None
    resolved = source_root.expanduser().resolve()
    if any(part in ("site-packages", "dist-packages") for part in resolved.parts):
        print(
            f"WARN: --source-root {resolved} is a Python installation directory; "
            "skip the source comparison (source_check=null)"
        )
        return None
    return verify_source_install(resolved, type(adapter).__module__, Path(inspect.getfile(type(adapter))))


def check_static(adapter: Any, interface: type) -> list[str]:
    """Only prove the Adapter implements the interface; methods are exercised by the logits run."""
    if isinstance(adapter, interface):
        return []
    return [f"Adapter does not implement {INTERFACE_NAME}"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-type", required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--source-root",
        type=Path,
        default=None,
        help="msModelSlim checkout root used for installation; omit when only the pip copy exists",
    )
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()

    import msmodelslim
    from msmodelslim.model.interface_hub import QuaRotInterface
    from msmodelslim.model.plugin_factory.plugin_model_factory import PluginModelFactory

    adapter = PluginModelFactory().create(args.model_type, args.model_path, args.trust_remote_code)
    errors = check_static(adapter, QuaRotInterface)

    source = _source_check(args.source_root, adapter)
    if source is not None and not source["source_matches_installed"]:
        errors.extend(source["errors"])

    result = {
        "interface": INTERFACE_NAME,
        "adapter_class": f"{type(adapter).__module__}:{type(adapter).__qualname__}",
        "installed_package_path": str(Path(msmodelslim.__file__).resolve()),
        "source_check": source,
        "status": "PASS" if not errors else "FAIL",
        "passed": not errors,
        "errors": errors,
    }
    destination = Path(args.output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / f"interface_validation.{INTERFACE_NAME}.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("status", "passed", "adapter_class")}, indent=2, ensure_ascii=False))
    print(f"wrote {path}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
