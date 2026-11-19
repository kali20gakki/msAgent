"""Restore a checkpoint without traversing paths substituted by a later round."""

from pathlib import Path

import pytest

from domain_agents.kernel import checkpoints
from domain_agents.kernel.context import KernelContext, plan_signature
from domain_agents.kernel.contracts import ContractError, atomic_json, read_json
from test_support import create_fixture


def _link(path, target, *, directory=False):
    try:
        path.symlink_to(target, target_is_directory=directory)
    except NotImplementedError:
        pytest.skip("symlinks unavailable")
    except OSError as exc:
        if getattr(exc, "winerror", None) != 1314:
            raise
        pytest.skip("Windows symlink privilege unavailable")


def _fixture(root, runtime_name="runtime/kernel.so"):
    root = root.resolve()
    brief, plan_ref = create_fixture(root)
    ctx = KernelContext.load(brief, root)
    plan = read_json(root / plan_ref)
    plan["runtime_files"] = [runtime_name]
    atomic_json(root / plan_ref, plan)
    return ctx, plan_ref, plan


def _publish(ctx, plan_ref, plan):
    checkpoints.register_plan(ctx, plan_ref, plan_signature(plan))
    ctx.evidence.mkdir()
    (ctx.evidence / "benchmark.log").write_text("measured baseline", encoding="utf-8")
    atomic_json(
        ctx.evidence / "decision.json",
        {
            "round": 0,
            "decision": "baseline",
            "best_round": 0,
            "artifacts": ["benchmark.log"],
        },
    )
    checkpoints.complete_round(ctx, 0, "baseline", "baseline complete", "decision.json")


@pytest.mark.parametrize("target_location", ["inward", "read_only", "dangling"])
def test_restore_replaces_runtime_leaf_link_itself(tmp_path, target_location):
    ctx, plan_ref, plan = _fixture(tmp_path)
    runtime = ctx.workspace / plan["runtime_files"][0]
    runtime.parent.mkdir()
    runtime.write_bytes(b"measured kernel")
    _publish(ctx, plan_ref, plan)

    target = ctx.run_root / "inputs/resolved.json" if target_location == "read_only" else ctx.workspace / "other.bin"
    if target_location == "inward":
        target.write_bytes(b"target must survive")
    expected = target.read_bytes() if target.exists() else None
    runtime.unlink()
    _link(runtime, target)

    state = checkpoints.begin_attempt(ctx, resume=True)

    assert state["round"] == 0
    assert not runtime.is_symlink()
    assert runtime.read_bytes() == b"measured kernel"
    assert (target.read_bytes() if target.exists() else None) == expected


@pytest.mark.parametrize("redirect_inside", [True, False])
def test_restore_refuses_redirected_runtime_parent(tmp_path, redirect_inside):
    ctx, plan_ref, plan = _fixture(tmp_path)
    runtime = ctx.workspace / plan["runtime_files"][0]
    runtime.parent.mkdir()
    runtime.write_bytes(b"measured kernel")
    _publish(ctx, plan_ref, plan)

    target = ctx.workspace / "different" if redirect_inside else ctx.run_root / "inputs"
    target.mkdir(exist_ok=True)
    (target / runtime.name).write_bytes(b"unrelated")
    runtime.unlink()
    runtime.parent.rmdir()
    _link(runtime.parent, target, directory=True)

    with pytest.raises(ContractError, match="checkpoint roots changed|runtime path escapes"):
        checkpoints.begin_attempt(ctx, resume=True)
    assert runtime.parent.is_symlink()
    assert (target / runtime.name).read_bytes() == b"unrelated"


def test_valid_manifest_with_original_runtime_alias_still_restores(tmp_path):
    ctx, plan_ref, plan = _fixture(tmp_path)
    runtime = ctx.workspace / plan["runtime_files"][0]
    runtime.parent.mkdir()
    target = ctx.workspace / "built/kernel.so"
    target.parent.mkdir()
    target.write_bytes(b"measured implementation")
    _link(runtime, target)
    _publish(ctx, plan_ref, plan)
    target.write_bytes(b"incomplete rebuild")

    state = checkpoints.begin_attempt(ctx, resume=True)

    assert "built/kernel.so" in state["roots"]
    assert runtime.is_symlink()
    assert runtime.read_bytes() == b"measured implementation"


@pytest.mark.parametrize("name", [".kernel-attempt.lock", "kernel_exit.json", "result.json"])
def test_checkpoint_runtime_must_not_target_host_metadata(tmp_path, name):
    ctx, plan_ref, plan = _fixture(tmp_path, Path(name).as_posix())

    with pytest.raises(ContractError, match="overlap host files"):
        checkpoints.register_plan(ctx, plan_ref, plan_signature(plan))
