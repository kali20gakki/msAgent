"""Publish and restore complete kernel iterations independently of SDK sessions."""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import tempfile
from pathlib import Path

from .context import KernelContext, digest, plan_signature
from .contracts import ContractError, atomic_json, read_json, sync_directory
from .lifecycle import REPORT_NAME, exclusive_lock

# 检查点存放面（工作区内）。编排器的重试判据与监控面都按这两个名字读盘，
# 名字散落三处会漂移——此处是唯一来源。
STORE_NAME = ".kernel-checkpoints"
LATEST_NAME = "latest.json"


def _store(context):
    path = context.workspace / STORE_NAME
    if path.is_symlink():
        raise ContractError("checkpoint directory must not be a symlink")
    return context.writable(path)


def _read(context):
    path = _store(context) / LATEST_NAME
    if not path.exists():
        return None
    state = read_json(path)
    checksum = state.pop("checksum", None)
    if (state.get("version") != 1 or state.get("brief_sha256") != digest(context.brief)
            or digest(state) != checksum):
        raise ContractError("checkpoint is corrupt or belongs to a different frozen brief")
    return state


def last_completed_round(context: KernelContext) -> int | None:
    """Read without locking; atomic publication makes either generation complete."""
    state = _read(context)
    return state["round"] if state is not None and state["round"] >= 0 else None


def _overlap(path, other):
    return path.is_relative_to(other) or other.is_relative_to(path)


def _runtime_restore_root(context, name):
    declared = context.workspace / name
    if declared.name in {"", ".."}:
        raise ContractError(f"invalid checkpoint runtime path: {name}")
    # Resolve only the parent, including directory symlinks and junctions.
    # The runtime leaf may have been replaced by a symlink by the failed round.
    # Restore replaces the link itself without reading or writing its target.
    path = declared.parent.resolve() / declared.name
    if not path.is_relative_to(context.workspace):
        raise ContractError(f"checkpoint runtime path escapes workspace: {declared}")
    return path


def _roots(context, plan, source_dirs, *, restoring=False):
    roots = {context.scratch, context.evidence, context.writable("proposals")}
    roots.update(context.writable(name) for name in source_dirs)
    if plan:
        roots.add(context.writable(plan["source_dir"]))
        roots.update(_runtime_restore_root(context, name) if restoring else context.writable(name)
                     for name in plan["runtime_files"])
    workspace = context.workspace
    process = context.brief["process"]
    recipe = context.brief["baseline_reference"]["effective_config"]["launch_recipe"]
    # Check both protected names and resolved paths: a dirty leaf can change the
    # resolved spelling of a read-only path, but never its frozen declaration.
    protected = set(context.read_only)
    for name in (*process["read_only_paths"], process["result_path"], recipe):
        protected.add(Path(os.path.abspath(context.run_root / name)))
    protected.update((_store(context), context.result_path))
    protected.update(workspace / name for name in (
        REPORT_NAME, ".kernel-local-session.json", ".kernel-attempt.lock", ".kernel-spawn.lock",
        "handoff_brief.json", "kernel_brief.json", "spawn.json", "spawn.stdout.log", "spawn.stderr.log",
        "state.json", ".role-state.lock", "progress",
    ))
    for path in roots:
        if path == workspace or any(_overlap(path, reserved) for reserved in protected):
            raise ContractError(f"checkpoint roots overlap host files: {path}")
    return sorted(path for path in roots if not roots.intersection(path.parents))


def _hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _capture(path, workspace, objects, entries):
    if not path.exists() and not path.is_symlink():
        return
    name = path.relative_to(workspace).as_posix()
    mode = path.lstat().st_mode
    if stat.S_ISLNK(mode):
        entries[name] = {"link": os.readlink(path), "directory": path.is_dir()}
    elif stat.S_ISDIR(mode):
        entries[name] = {"dir": True}
        for child in sorted(path.iterdir()):
            _capture(child, workspace, objects, entries)
    elif stat.S_ISREG(mode):
        sha = _hash(path)
        blob = objects / sha
        if not blob.exists():
            # A killed writer can leave a temporary file, never a partial object.
            with tempfile.NamedTemporaryFile(dir=objects, delete=False) as stream:
                tmp = Path(stream.name)
            try:
                shutil.copyfile(path, tmp)
                if _hash(tmp) != sha:
                    raise ContractError(f"file changed while checkpointing: {path}")
                with tmp.open("r+b") as stream:
                    os.fsync(stream.fileno())
                os.replace(tmp, blob)
            finally:
                tmp.unlink(missing_ok=True)
        entries[name] = {"sha256": sha, "mode": stat.S_IMODE(mode)}
    else:
        raise ContractError(f"checkpoint contains an unsupported special file: {path}")


def _publish(context, number, decision, summary, evidence, plan_ref=None, plan_sha=None, source_dirs=(),
             best_round=None, *, model_best_round=None, round_budget=None):
    store = _store(context)
    objects = store / "objects"
    objects.mkdir(exist_ok=True)
    entries = {}
    plan = None
    if plan_ref:
        frozen_plan = read_json(context.evidence_reference(plan_ref))
        if plan_signature(frozen_plan) != plan_sha:
            raise ContractError("kernel context changed since checkpoint publication")
        # Remote runtime paths belong to their SSH/Docker targets, never to the
        # controller filesystem. Their immutable snapshots are in evidence_dir.
        plan = {"source_dir": frozen_plan["source_dir"],
                "runtime_files": [] if frozen_plan.get("targets") is not None
                else frozen_plan["runtime_files"]}
    roots = _roots(context, plan, source_dirs)
    for path in roots:
        _capture(path, context.workspace, objects, entries)
    if evidence and "sha256" not in entries.get(evidence, {}):
        raise ContractError("checkpoint evidence must identify a regular file in evidence_dir")
    state = {"version": 1, "brief_sha256": digest(context.brief), "round": number,
             "decision": decision, "summary": summary, "evidence": evidence, "best_round": best_round,
             "model_best_round": model_best_round,
             "plan_ref": plan_ref, "plan_sha256": plan_sha, "plan_paths": plan, "source_dirs": list(source_dirs),
             "roots": [p.relative_to(context.workspace).as_posix() for p in roots],
             "entries": entries}
    if context.brief["process"].get("round_budget") is not None:
        from .round_budget import initial
        previous = _read(context)
        state["round_budget"] = (round_budget if round_budget is not None else
                                 previous["round_budget"] if previous else initial(context))
        from .round_budget import validate_snapshot_progress
        validate_snapshot_progress(context, previous, state)
    sync_directory(objects)
    atomic_json(store / LATEST_NAME, {**state, "checksum": digest(state)})
    return state


def register_plan(context, plan_ref, plan_sha):
    """Pin isolated source and runtime files before prepare modifies any state."""
    with exclusive_lock(_store(context) / "write.lock"):
        state = _read(context)
        if state and state["plan_ref"] == plan_ref and state["plan_sha256"] == plan_sha:
            return
        if state and (state["round"] != -1 or state["plan_ref"]):
            raise ContractError("cannot change checkpoint plan after optimization starts")
        _publish(context, -1, "initial", "Before baseline preparation", None, plan_ref, plan_sha,
                 state["source_dirs"] if state else ())


def track_source(context, source_dir):
    """Enroll an existing, dedicated source directory before the first source edit."""
    source = context.writable(source_dir)
    name = source.relative_to(context.workspace)
    if (not name.parts or name.parts[0].startswith(".") or not source.is_dir()
            or source.is_relative_to(context.scratch) or source.is_relative_to(context.evidence)):
        raise ContractError("track-source requires an existing isolated source directory outside scratch/evidence")
    with exclusive_lock(_store(context) / "write.lock"):
        state = _read(context)
        if state is None or state["round"] != -1:
            raise ContractError("track-source must be called before baseline publication")
        sources = sorted({*state["source_dirs"], name.as_posix()})
        # Preserve the launch snapshot. Only enroll the newly declared directory
        # so interrupted baseline preparation still restarts at the initial state.
        roots = _roots(context, state["plan_paths"], sources)
        if name.as_posix() not in state["source_dirs"]:
            if any(source.is_relative_to(root) or root.is_relative_to(source)
                   for root in _roots(context, state["plan_paths"], state["source_dirs"])):
                raise ContractError("source directory already overlaps a managed checkpoint root")
            _capture(source, context.workspace, _store(context) / "objects", state["entries"])
            state["roots"] = [p.relative_to(context.workspace).as_posix() for p in roots]
            state["source_dirs"] = sources
            atomic_json(_store(context) / LATEST_NAME, {**state, "checksum": digest(state)})
    return {"source_dirs": sources}


def complete_round(context, number, decision, summary, evidence, *, local_harness=False):
    """Publish a checkpoint; local harnesses select its number under the write lock."""
    automatic = local_harness and number is None
    if ((not automatic and (type(number) is not int or number < 0))
            or not isinstance(summary, str) or not summary.strip()):
        raise ContractError("checkpoint requires a nonnegative round and nonempty summary")
    path = context.writable(context.evidence / evidence)
    if not path.is_relative_to(context.evidence) or not path.is_file():
        raise ContractError("checkpoint evidence must identify a file in evidence_dir")
    reference = path.relative_to(context.workspace).as_posix()
    with exclusive_lock(_store(context) / "write.lock"):
        state = _read(context)
        if state is None:
            raise ContractError("kernel must be started or prepared before checkpoint")
        if automatic:
            number = state["round"] + 1
        if decision not in ({"baseline"} if number == 0 else {"keep", "rollback"}):
            raise ContractError("checkpoint requires baseline at round 0, then keep or rollback")
        if state["round"] == number and (state["decision"], state["summary"], state["evidence"]) == (
                decision, summary, reference):
            return {"round": number, "decision": decision}  # Lost CLI reply; do not recapture dirty work.
        if number != state["round"] + 1:
            raise ContractError(f"checkpoint expected round {state['round'] + 1}, got {number}")
        retained = decision in {"baseline", "keep"}
        best = number if retained else state["best_round"]
        # Older manifests did not track a separate model incumbent. Their
        # published baseline is the only model anchor we can infer.
        model_best = 0 if decision == "baseline" else state.get("model_best_round", 0)
        if not local_harness:
            # Free-form SDK roles use a small receipt instead of a specific test harness.
            # Bind the decision to this iteration and actual measurement/failure logs.
            receipt = read_json(path)
            scope = receipt.get("scope", "operator")
            if scope not in ("operator", "model"):
                raise ContractError("checkpoint evidence scope must be operator or model")
            if scope == "model":
                best = number if retained else model_best
                model_best = best
            if (type(receipt.get("round")) is not int or receipt["round"] != number
                    or receipt.get("decision") != decision or type(receipt.get("best_round")) is not int
                    or receipt["best_round"] != best):
                raise ContractError("checkpoint evidence must match round, decision and selected best_round")
            artifacts = receipt.get("artifacts")
            if not isinstance(artifacts, list) or not artifacts:
                raise ContractError("checkpoint evidence requires a nonempty artifacts list")
            for artifact in artifacts:
                if not isinstance(artifact, str) or Path(artifact).is_absolute():
                    raise ContractError("checkpoint artifacts must be evidence_dir-relative paths")
                file = context.writable(context.evidence / artifact)
                if (not file.is_relative_to(context.evidence) or file == path or not file.is_file()
                        or file.stat().st_size == 0):
                    raise ContractError(f"missing or empty checkpoint measurement artifact: {artifact}")
        _publish(context, number, decision, summary, reference, state["plan_ref"], state["plan_sha256"],
                 state["source_dirs"], best, model_best_round=model_best)
    return {"round": number, "decision": decision}


def _restore(context, state):
    roots = _roots(context, state["plan_paths"], state["source_dirs"], restoring=True)
    names = [p.relative_to(context.workspace) for p in roots]
    if [p.as_posix() for p in names] != state["roots"]:
        # Older manifests recorded the resolved target of a runtime symlink that
        # already existed at publication. Accept that layout only when the same
        # validated roots still match the published manifest exactly.
        roots = _roots(context, state["plan_paths"], state["source_dirs"])
        names = [p.relative_to(context.workspace) for p in roots]
        if [p.as_posix() for p in names] != state["roots"]:
            raise ContractError("checkpoint roots changed since publication")
    store = _store(context)
    # Validate and materialize everything first. If interrupted during replacement,
    # the immutable checkpoint is still authoritative and the next restore repeats.
    with tempfile.TemporaryDirectory(prefix="restore-", dir=store) as tmp:
        staging = Path(tmp) / "new"
        staging.mkdir()
        for name, entry in sorted(state["entries"].items()):
            rel = Path(name)
            if (rel.is_absolute() or ".." in rel.parts or not any(rel.is_relative_to(r) for r in names)
                    or any("link" in state["entries"].get(p.as_posix(), {}) for p in rel.parents)):
                raise ContractError(f"invalid checkpoint entry: {name}")
            dest = staging / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if entry.get("dir"):
                dest.mkdir(exist_ok=True)
            elif "link" in entry:
                dest.symlink_to(entry["link"], target_is_directory=entry["directory"])
            else:
                sha = entry["sha256"]
                if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
                    raise ContractError("invalid checkpoint object id")
                shutil.copyfile(store / "objects" / sha, dest)
                if _hash(dest) != sha:
                    raise ContractError(f"checkpoint object is corrupt: {name}")
                dest.chmod(entry["mode"])
        if state["plan_ref"]:
            # A plan inside a tracked directory may have been damaged by the
            # interrupted round. Validate its restored copy before installing it.
            path = context.evidence_reference(state["plan_ref"])
            if any(path.is_relative_to(root) for root in roots):
                path = staging / path.relative_to(context.workspace)
            if plan_signature(read_json(path)) != state["plan_sha256"]:
                raise ContractError("kernel context changed since checkpoint publication")
        for index, (root, name) in enumerate(zip(roots, names)):
            try:
                root.lstat()
            except FileNotFoundError:
                pass
            else:
                os.replace(root, Path(tmp) / f"previous-{index}")
            replacement = staging / name
            if replacement.is_symlink() or replacement.exists():
                root.parent.mkdir(parents=True, exist_ok=True)
                os.replace(replacement, root)


def validate_attempt(context, *, resume):
    state = _read(context)
    if not resume:
        if state is not None:
            raise ContractError("kernel checkpoint already exists; resume the original brief with --resume")
        session = context.workspace / ".kernel-local-session.json"
        if session.exists() and read_json(session).get("brief_sha256") != digest(context.brief):
            raise ContractError("workspace already belongs to a different brief")
    elif state is None:
        raise ContractError("no kernel checkpoint for this brief; start a fresh attempt")
    elif (context.evidence / "invocation_receipt.json").exists():
        raise ContractError("kernel already delivered a final invocation receipt")
    return state


def begin_attempt(context, *, resume):
    with exclusive_lock(_store(context) / "write.lock"):
        from .runtime_install import recover_install
        if recover_install(context) is not None:
            raise ContractError("kernel already installed its delivery; collect instead of restoring a checkpoint")
        state = validate_attempt(context, resume=resume)
        if not resume:
            # A published quota checkpoint must always have its original timer.
            # If publication fails, a retry reuses this timer without extending it.
            context.start()
            state = _publish(context, -1, "initial", "Before baseline preparation", None)
            return state
        if context.brief["process"].get("round_budget") and not (context.workspace / ".kernel-local-session.json").is_file():
            raise ContractError("quota resume requires the original session time record")
        context.start(renew=context.brief["process"].get("round_budget") is None)
        _restore(context, state)
        if state["plan_ref"] and state["round"] >= 0:
            plan = context.plan(state["plan_ref"])
            if plan.get("targets") is not None:
                # Restoring controller files alone cannot undo a partially
                # deployed candidate. Reinstall and revalidate every target
                # before allowing the SDK to continue from the checkpoint.
                from .distributed import restore
                restored = restore(context, plan)
                if restored["runtime_revalidation_required"]:
                    raise ContractError("distributed checkpoint requires target runtime revalidation")
        # An interrupted SDK can write its final JSON before returning for review.
        # A fresh invocation must deliver its own result for review and collection.
        context.result_path.unlink(missing_ok=True)
        return state
