"""Invocation-local paths and execution context."""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .contracts import ContractError, atomic_json, check_brief, read_json, require

LOCAL_PROFILE = "kernel-local-v0.2"


def contained(root: Path, value: str | Path) -> Path:
    root = root.resolve()
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = root / candidate
    candidate = candidate.resolve()
    if not candidate.is_relative_to(root):
        raise ContractError(f"path escapes {root}: {value}")
    return candidate


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


@dataclass
class KernelContext:
    brief: dict
    run_root: Path
    workspace: Path
    evidence: Path
    scratch: Path
    result_path: Path
    read_only: tuple[Path, ...]
    warnings: list[str]

    @classmethod
    def load(cls, brief_path: Path, run_root: Path) -> KernelContext:
        return cls.from_brief(read_json(brief_path), run_root)

    @classmethod
    def from_brief(cls, brief: dict, run_root: Path) -> KernelContext:
        """Use the same path and contract rules for execution and evidence verification."""
        warnings = check_brief(brief)
        hardware = brief["identity"]["hardware"]
        hosts = {}
        for node in hardware["nodes"]:
            if node["host"] in hosts or len(node["cards"]) != len(set(node["cards"])):
                raise ContractError("hardware nodes/cards must not contain duplicates")
            hosts[node["host"]] = set(node["cards"])
        grant = brief["resource_grant"]
        if grant:
            seen = set()
            for node in grant["nodes"]:
                host, cards = node["host"], node["cards"]
                if (host in seen or host not in hosts or not set(cards).issubset(hosts[host])
                        or len(cards) != len(set(cards))):
                    raise ContractError("resource grant must be a unique subset of hardware nodes/cards")
                seen.add(host)
            if not set(grant["service_ports"]).issubset(seen):
                raise ContractError("service_ports references an ungranted node")
        root = run_root.resolve()
        process = brief["process"]
        workspace = contained(root, process["workspace_dir"])
        if workspace == root:
            raise ContractError("workspace must be a dedicated subdirectory of run root")
        def read_path(value: str) -> Path:
            path = Path(value)
            return path.resolve() if path.is_absolute() else contained(root, value)

        readonly = tuple(read_path(p) for p in process["read_only_paths"])
        recipe = read_path(brief["baseline_reference"]["effective_config"]["launch_recipe"])
        if not any(recipe == p or recipe.is_relative_to(p) for p in readonly):
            raise ContractError("launch_recipe must be covered by process.read_only_paths")
        context = cls(brief, root, workspace,
                      contained(workspace, contained(root, process.get("evidence_dir", str(workspace / "evidence")))),
                      contained(workspace, contained(root, process.get("scratch_dir", str(workspace / "scratch")))),
                      contained(workspace, contained(root, process["result_path"])),
                      readonly, warnings)
        for path in (context.evidence, context.scratch, context.result_path):
            context.writable(path)
        return context

    def writable(self, value: str | Path) -> Path:
        path = contained(self.workspace, value)
        if any(path == p or path.is_relative_to(p) or p.is_relative_to(path) for p in self.read_only):
            raise ContractError(f"write overlaps read_only_paths: {path}")
        return path

    def evidence_reference(self, value: str) -> Path:
        candidate = Path(value)
        path = candidate.resolve() if candidate.is_absolute() else contained(self.run_root, value)
        allowed = [Path(p).resolve() if Path(p).is_absolute() else contained(self.run_root, p)
                   for p in self.brief["shared_evidence"]["prior_artifacts"]]
        if path not in allowed:
            raise ContractError("kernel context must be listed in shared_evidence.prior_artifacts")
        if not (path.is_relative_to(self.workspace) or any(
                path == p or path.is_relative_to(p) for p in self.read_only)):
            raise ContractError("external evidence must be covered by process.read_only_paths")
        return path

    def plan(self, value: str) -> dict:
        plan = read_json(self.evidence_reference(value))
        if plan.get("local_profile") != LOCAL_PROFILE:
            raise ContractError(f"kernel context requires local_profile={LOCAL_PROFILE}")
        source = self.writable(require(plan, "source_dir", str))
        if source == self.workspace or any(
            p == source or p.is_relative_to(source) for p in (self.evidence, self.scratch, self.result_path)
        ):
            raise ContractError("source_dir must not contain workspace outputs or snapshots")
        if not source.is_dir():
            raise ContractError(f"source_dir must be an existing isolated directory: {source}")
        files = require(plan, "files", list)
        if not files or any(not isinstance(f, str) or not f for f in files):
            raise ContractError("kernel context files must be nonempty relative file paths")
        if any(Path(name).is_absolute() for name in files):
            raise ContractError("source files must be relative paths")
        source_files = [contained(source, name) for name in files]
        if len(set(source_files)) != len(files):
            raise ContractError("duplicate source file entries")
        actual = {path.resolve() for path in source.rglob("*") if path.is_file()}
        if not actual.issubset(set(source_files)):
            raise ContractError("isolated source contains files outside the declared allowlist")
        if not actual:
            raise ContractError("isolated source must contain at least one file")
        plan["_source_path"] = str(source)
        return plan

    def start(self, *, renew: bool = False) -> dict:
        control = self.brief["process"].get("budget_control")
        if control is not None and control["started_epoch"] is None:
            raise ContractError("budget_control requires the original role start before execution")
        path = self.writable(self.workspace / ".kernel-local-session.json")
        signature = digest(self.brief)
        if path.exists():
            state = read_json(path)
            if state.get("brief_sha256") != signature:
                raise ContractError("workspace already belongs to a different brief; use a new workspace")
            if not renew:
                return state
        now = time.time()
        state = {"brief_sha256": signature, "started_epoch": now,
                 "started": datetime.fromtimestamp(now, UTC).isoformat(),
                 "brief_id": self.brief["brief_id"], "local_profile": LOCAL_PROFILE}
        if self.brief["resource_grant"] is not None and "budget_control" not in self.brief["process"]:
            from .contracts import finite_number
            try:
                seconds = float(os.environ["TUNER_DOMAIN_E2E_TIMEOUT_S"])
            except (KeyError, ValueError) as exc:
                raise ContractError("leased execution requires TUNER_DOMAIN_E2E_TIMEOUT_S") from exc
            state["env_timeout_s"] = finite_number(seconds, "TUNER_DOMAIN_E2E_TIMEOUT_S", positive=True)
        atomic_json(path, state)
        return state

    def remaining(self, *, allow_expired: bool = False) -> float:
        state = self.start()
        started = state["started_epoch"]
        elapsed = time.time() - started
        if elapsed < 0:
            raise ContractError("clock moved backwards; refusing to extend execution window")
        control = self.brief["process"].get("budget_control")
        if control is not None:
            deadline = control["deadline_epoch"]
            remaining = deadline - time.time() if deadline is not None else float("inf")
            # Admission reads the actual clock; individual restore/validation commands
            # retain a window after expiry so a budget never prevents clean delivery.
            return remaining if allow_expired else max(120, remaining)
        limits = [self.brief["process"]["deadline_wall_clock_s"]]
        grant = self.brief["resource_grant"]
        if grant:
            limits.extend([grant["lease_window_s"], state["env_timeout_s"]])
        remaining = min(limits) - elapsed
        if remaining <= 0 and not allow_expired:
            raise ContractError("local execution budget/lease expired")
        return remaining


def source_manifest(plan: dict) -> dict[str, str]:
    root = Path(plan["_source_path"])
    return {name: hashlib.sha256(contained(root, name).read_bytes()).hexdigest()
            for name in plan["files"] if contained(root, name).is_file()}


def plan_signature(plan: dict) -> str:
    return digest({k: v for k, v in plan.items() if not k.startswith("_")})
