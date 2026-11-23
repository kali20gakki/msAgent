"""Shared deployment CLI; all state is private to the caller's directory."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

from .manager import DeploymentManager
from .plan import PlanError, candidate_overlay, from_resolved, validate_plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["validate", "probe", "start", "status", "stop", "smoke"])
    parser.add_argument("--resolved", type=Path)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--brief", type=Path)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--candidate-resolved", type=Path)
    args = parser.parse_args(argv)
    try:
        manager = DeploymentManager(args.state_dir)
        context, brief = None, None
        if args.brief:
            from domain_agents.kernel.context import KernelContext
            if args.run_root is None:
                raise PlanError("--brief requires --run-root")
            context = KernelContext.load(args.brief, args.run_root)
            context.writable(args.state_dir)
            if args.state_dir.resolve() != (context.workspace / "evidence" / "model-service").resolve():
                raise PlanError("Kernel state-dir must be <workspace>/evidence/model-service for guaranteed cleanup")
            brief = context.brief
        if args.action in {"stop", "status", "smoke"}:
            if context and args.action == "smoke":
                context.remaining()
            if context and args.action == "smoke":
                from domain_agents.kernel.progress import model_service_operation
            with model_service_operation(context, args.action) if context and args.action == "smoke" else nullcontext():
                result = {"stop": manager.stop, "status": lambda: manager.status(health=True), "smoke": manager.smoke}[args.action]()
        else:
            if args.resolved is None:
                raise PlanError("--resolved is required")
            resolved = json.loads(args.resolved.read_text(encoding="utf-8"))
            if not isinstance(resolved, dict):
                raise PlanError("resolved must be an object")
            plan = resolved.get("deployment")
            if brief:
                # The CLI never accepts a different recipe or a state directory outside workspace.
                recipe = Path(brief["baseline_reference"]["launch"]["recipe_ref"]).resolve()
                if recipe != args.resolved.resolve():
                    raise PlanError("resolved recipe differs from frozen brief")
                grant = brief["resource_grant"]
                if grant is None:
                    raise PlanError("model deployment requires resource_grant")
                remaining = context.remaining()
                if plan is None:
                    plan = from_resolved(resolved, host=grant["nodes"][0]["host"],
                        workspace=str(context.scratch / "model-service"), lease_seconds=grant["lease_window_s"])
            else:
                grant, remaining = None, None
                plan = plan or from_resolved(resolved)
            if args.candidate_resolved:
                if context is None:
                    raise PlanError("candidate overlays require --brief and --run-root")
                context.writable(args.candidate_resolved)
                candidate = json.loads(args.candidate_resolved.read_text(encoding="utf-8"))
                if not isinstance(candidate, dict) or "deployment" not in candidate:
                    raise PlanError("candidate-resolved requires a deployment object")
                plan = candidate_overlay(plan, candidate["deployment"])
            if grant is not None:
                plan = {**plan, "lease_seconds": min(plan["lease_seconds"], grant["lease_window_s"])}
            plan = validate_plan(plan, grant)
            if args.action == "validate":
                result = {"ok": True, "deployment": plan}
            elif args.action == "probe":
                result = manager.probe(plan)
            else:
                import time
                if context:
                    from domain_agents.kernel.progress import model_service_operation
                with model_service_operation(context, args.action) if context else nullcontext():
                    result = manager.start(plan, grant=grant, deadline_epoch=time.time() + remaining if remaining else None)
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        return 0 if args.action != "status" or result["state"] in {"ready", "stopped"} else 1
    except (PlanError, OSError, ValueError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
