"""Runtime-neutral command line for Kernel Agent local support."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .artifacts import inspect_output, pack
from .context import KernelContext
from .contracts import ContractError
from .delivery import deliver, negative_result
from .iterations import restore
from .package import apply_package
from .testing import prepare, self_test


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brief", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True,
                        help="Explicit head-side run root (local draft profile)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("validate-input")
    sub.add_parser("validate-output")
    sub.add_parser("render-prompt")
    p = sub.add_parser("restore")
    p.add_argument("--context", required=True)
    p.add_argument("--label")
    p = sub.add_parser("apply-package")
    p.add_argument("--package", type=Path, required=True)
    p.add_argument("--target", type=Path, required=True)
    p.add_argument("--reverse", action="store_true")
    p = sub.add_parser("prepare")
    p.add_argument("--context", required=True, help="run-root relative prior_artifacts reference")
    p = sub.add_parser("test")
    p.add_argument("--context", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--host")
    p.add_argument("--allow-local-execution", action="store_true")
    p = sub.add_parser("pack")
    p.add_argument("--context", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--summary", required=True)
    p.add_argument("--proposal-template")
    p.add_argument("--result-template")
    p = sub.add_parser("deliver")
    p.add_argument("--context", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--summary", required=True)
    p.add_argument("--rationale", required=True)
    p.add_argument("--expected-metric", required=True)
    p.add_argument("--expected-delta-pct", type=float, required=True)
    p.add_argument("--conditions", required=True)
    p.add_argument("--confidence", choices=["low", "medium", "high"], default="low")
    p.add_argument("--status", choices=["completed", "partial"], default="completed")
    p.add_argument("--turns-used", type=int, required=True)
    p.add_argument("--runtime", required=True)
    p = sub.add_parser("negative-result")
    p.add_argument("--status", choices=["needs_input", "failed", "exhausted"], required=True)
    p.add_argument("--detail", required=True)
    p.add_argument("--turns-used", type=int, required=True)
    p.add_argument("--runtime", required=True)
    p.add_argument("--budget-exhausted", action="store_true")
    args = parser.parse_args(argv)
    try:
        context = KernelContext.load(args.brief, args.run_root)
        code = 0
        if args.command == "validate-input":
            output = {"ok": True, "contract_version": "1.3", "framework_accepted": False,
                      "warnings": context.warnings, "workspace": str(context.workspace)}
        elif args.command == "render-prompt":
            from importlib.resources import files
            prompt = files("resources").joinpath("configs/default/prompts/roles/kernel/agent.md").read_text(encoding="utf-8")
            print(prompt + "\n\n## 本次输入 JSON\n\n```json\n"
                  + json.dumps(context.brief, ensure_ascii=False, indent=2) + "\n```\n"
                  + f"\n本地启动器解析的 run_root：{context.run_root}\nworkspace：{context.workspace}\n"
                  + "\nI/O 基于 domain_agent_io_contract.md v1.3（domain/slot 字段合并形）；domain='kernel' 即路由键。")
            return 0
        elif args.command == "prepare":
            output = prepare(context, args.context)
        elif args.command == "restore":
            output = restore(context, args.context, args.label)
        elif args.command == "apply-package":
            output = apply_package(context.writable(args.package), context.writable(args.target), reverse=args.reverse)
        elif args.command == "test":
            output = self_test(context, args.context, args.label,
                               allow_execution=args.allow_local_execution, host=args.host)
            code = 0 if output["ok"] else 1
        elif args.command == "pack":
            output = pack(context, args.context, args.label, summary=args.summary,
                          proposal_template=args.proposal_template, result_template=args.result_template)
        elif args.command == "deliver":
            output = deliver(context, args.context, args.label, summary=args.summary,
                             rationale=args.rationale, expected_metric=args.expected_metric,
                             expected_delta_pct=args.expected_delta_pct, conditions=args.conditions,
                             confidence=args.confidence, status=args.status,
                             turns_used=args.turns_used, runtime=args.runtime)
        elif args.command == "negative-result":
            output = negative_result(context, status=args.status, detail=args.detail,
                                     turns_used=args.turns_used, runtime=args.runtime,
                                     budget_exhausted=args.budget_exhausted)
        else:
            output = inspect_output(context)
            code = 0 if output["structurally_readable"] else 1
        print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))
        return code
    except (ContractError, OSError, ValueError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2
