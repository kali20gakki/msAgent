"""Apply or reverse a measured local package in an explicitly supplied isolated tree."""

from pathlib import Path

from .context import contained
from .contracts import ContractError, read_json
from .validation import file_hash


def apply_package(directory: Path, target: Path, *, reverse: bool = False) -> dict:
    directory, target = Path(directory).resolve(), Path(target).resolve()
    if not target.is_dir() or target == directory or directory.is_relative_to(target) or target.is_relative_to(directory):
        raise ContractError("target must be an existing isolated tree separate from the package")
    report = read_json(directory / "package_manifest.json")
    if not isinstance(report.get("files"), list) or not report["files"]:
        raise ContractError("package requires a nonempty files list")
    writes = []
    seen = set()
    for change in report["files"]:
        if not isinstance(change, dict) or not {"path", "sha256", "baseline_sha256"}.issubset(change):
            raise ContractError("package file requires path and both fingerprints")
        name = change["path"]
        if not isinstance(name, str) or not name or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ContractError("package file path must be relative without traversal")
        destination = contained(target, name)
        if destination == target or (destination.exists() and not destination.is_file()):
            raise ContractError("package file destination must be a file")
        if any(parent.exists() and not parent.is_dir() for parent in destination.parents if parent != target):
            raise ContractError("package file parent is not a directory")
        if destination in seen:
            raise ContractError("duplicate package file")
        seen.add(destination)
        current = file_hash(destination) if destination.is_file() else None
        expected = change["sha256"] if reverse else change["baseline_sha256"]
        desired = change["baseline_sha256"] if reverse else change["sha256"]
        if current != expected:
            raise ContractError(f"target differs from package base: {name}")
        source = contained(directory / ("baseline-files" if reverse else "files"), name)
        if desired is not None and file_hash(source) != desired:
            raise ContractError(f"package content fingerprint differs: {name}")
        writes.append((destination, source, desired))
    # Validate the entire package and base before touching any file.
    for destination, source, desired in writes:
        if desired is None:
            destination.unlink()
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(source.read_bytes())
    for destination, _, desired in writes:
        if (file_hash(destination) if destination.is_file() else None) != desired:
            raise ContractError("applied package fingerprint mismatch")
    return {"applied": len(writes), "reverse": reverse, "target": str(target), "runtime_revalidation_required": True}
