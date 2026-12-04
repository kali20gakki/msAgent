"""Runtime-neutral command line for Kernel Agent local support."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .artifacts import inspect_output, pack
from .checkpoints import complete_round, track_source
from .context import KernelContext
from .contracts import ContractError
from .delivery import deliver, negative_result
from .iterations import restore
from .package import apply_package
from .source_git import BEST, SourceGit
from .testing import prepare, self_test



def _json_arg(args, name: str) -> dict | None:
    """出：该旗标解析出的对象；旗标缺席＝None。

    坏 JSON 当场抛（ContractError 由调用层统一转非零退出）——交卷面的数
    读不出就不该静默丢掉，那正是「测了却没人知道」的来源。
    """
    raw = getattr(args, name, None)
    if raw is None:
        return None
    flag = "--" + name.replace("_", "-")
    try:
        value = json.loads(raw)
    except ValueError as exc:
        raise ContractError(f"{flag} 不是合法 JSON：{exc}") from exc
    if not isinstance(value, dict):
        raise ContractError(f"{flag} 应为 JSON 对象")
    return value


def _claimed_latency(args) -> dict | None:
    """出：``--claimed-latency`` 解析出的对象（薄包装，见 :func:`_json_arg`）。"""
    return _json_arg(args, "claimed_latency")


def _claimed_throughput(args) -> dict | None:
    """出：``--claimed-throughput`` 解析出的对象（薄包装，同上）。"""
    return _json_arg(args, "claimed_throughput")

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brief", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True,
                        help="Explicit head-side run root (local draft profile)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("validate-input")
    sub.add_parser("validate-output")
    sub.add_parser("render-prompt")
    p = sub.add_parser("aisbench-prepare", help="Prepare the Kernel deployment and perf order")
    p.add_argument("--sequence", required=True)
    p.add_argument("--overlay", type=Path, help="Candidate loader paths and cwd by service ID")
    p = sub.add_parser("aisbench-collect", help="Read verified native Kernel performance results")
    p.add_argument("--sequence", required=True)
    p = sub.add_parser("workflow-evaluate", help="Evaluate model rounds with verified candidate accounting")
    p.add_argument("--next-candidate-id")
    p.add_argument("--estimate-seconds", type=float)
    p.add_argument("--exit-seconds", type=float, default=120)
    p.add_argument("--estimate-evidence", action="append")
    p = sub.add_parser("workflow-handoff", help="End blocked work promptly with evidence, without claiming exhaustion")
    p.add_argument("--reason", required=True)
    p.add_argument("--evidence", action="append", required=True, help="Evidence-dir relative blocker report/log")
    p = sub.add_parser("runtime-capture", help="Capture default installed Python sources before isolated optimization")
    p.add_argument("--file", action="append", required=True, help="vllm_ascend-relative module path including package name")
    sub.add_parser("kernel-config", help="Show effective frozen Kernel configuration")
    p = sub.add_parser("knowledge-search", help="Query KB with host environment facts from the frozen brief")
    p.add_argument("--request", type=Path, required=True)
    p = sub.add_parser("operator-start", help="Count one operator optimization task before editing")
    p.add_argument("--candidate-id", required=True)
    for command in ("operator-finish", "operator-abort"):
        p = sub.add_parser(command, help="Save operator completion or verified rollback after interruption")
        p.add_argument("--trial", required=True)
        p.add_argument("--model-rounds", default="[]", help="JSON array of new model-history round numbers")
    p = sub.add_parser("cann-source-check", help="Check automatic CANN clone authorization before network access")
    p.add_argument("--repo", choices=["ops-nn", "ops-transformer", "ops-math", "ops-cv"], required=True)
    p.add_argument("--branch", required=True)
    p = sub.add_parser("track-source", help="Enroll an isolated source/build directory before editing")
    p.add_argument("--source-dir", required=True, help="Existing dedicated directory in the kernel workspace")
    p = sub.add_parser("checkpoint", help="Publish a completed baseline or optimization round")
    p.add_argument("--round", type=int, required=True)
    p.add_argument("--decision", choices=["baseline", "keep", "rollback"], required=True)
    p.add_argument("--summary", required=True, help="Outcome, selected best and next step")
    p.add_argument("--evidence", required=True, help="Completed measurement/decision file relative to evidence_dir")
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
    p.add_argument("--allow-local-execution", "--allow-execution", dest="allow_local_execution", action="store_true")
    p = sub.add_parser("inspect-targets")
    p.add_argument("--context", required=True)
    p.add_argument("--allow-execution", action="store_true")
    p = sub.add_parser("fetch-source")
    p.add_argument("--context", required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--allow-execution", action="store_true")
    p = sub.add_parser("source-init", help="record the operator baseline before editing")
    p.add_argument("--source-dir", required=True)
    p.add_argument("--file", action="append", required=True, dest="files",
                   help="owned path relative to source-dir, including planned additions")
    for command in ("source-attempt", "source-accept", "source-reject"):
        p = sub.add_parser(command)
        p.add_argument("--label", required=True, help="candidate-NNN")
    p = sub.add_parser("source-restore", help="restore and select an earlier retained source revision")
    p.add_argument("--label", required=True, help="baseline or an accepted candidate-NNN")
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
    # 延迟声明面（TTFT/TPOT）：一个旗标传整个对象，键面见 IO 规约 §3。
    # 自己跑过 E2E pair 的代理用它交数，不要自造顶层键（表外键会被拒收，
    # 真测出来的数字连带整卷一起被拒——真机 115 实锤）
    p.add_argument("--claimed-latency", metavar="JSON",
                   help='延迟声明 JSON，如 \'{"ttft_ms": 101.3, "tpot_ms": 10.9}\'')
    # 吞吐声明面：算出 claimed_e2e_delta_pct 的那两个绝对读数。没有这个位时
    # 代理只能把它们塞进 claimed_vs 的自由文本，机器读不出来（真机实锤）
    p.add_argument("--claimed-throughput", metavar="JSON",
                   help='吞吐声明 JSON，如 \'{"throughput_qps": 169.78,'
                        ' "baseline_throughput_qps": 157.33}\'')
    # 轮级延迟（label → 两轴毫秒读数）：自己跑 E2E pair 的代理用它交逐轮账，
    # 降幅由 baseline 轮同轴读数自动折算
    p.add_argument("--round-latency", metavar="JSON",
                   help='逐轮延迟 JSON，如 \'{"baseline": {"ttft_ms": 110.2},'
                        ' "candidate-001": {"ttft_ms": 101.3}}\'')
    p = sub.add_parser("negative-result")
    p.add_argument("--status", choices=["needs_input", "failed", "exhausted"], required=True)
    p.add_argument("--detail", required=True)
    p.add_argument("--turns-used", type=int, required=True)
    p.add_argument("--runtime", required=True)
    p.add_argument("--budget-exhausted", action="store_true")
    p.add_argument("--claimed-latency", metavar="JSON", help="同 deliver 的同名旗标")
    p.add_argument("--claimed-throughput", metavar="JSON", help="同 deliver 的同名旗标")
    p.add_argument("--round-latency", metavar="JSON", help="同 deliver 的同名旗标")
    args = parser.parse_args(argv)
    try:
        context = KernelContext.load(args.brief, args.run_root)
        code = 0
        if args.command == "validate-input":
            output = {"ok": True, "contract_version": "1.3", "framework_accepted": False,
                      "warnings": context.warnings, "workspace": str(context.workspace)}
        elif args.command == "render-prompt":
            from importlib.resources import files
            prompt = files("domain_agents.kernel").joinpath("agent.md").read_text(encoding="utf-8")
            print(prompt + "\n\n## 本次输入 JSON\n\n```json\n"
                  + json.dumps(context.brief, ensure_ascii=False, indent=2) + "\n```\n"
                  + f"\n本地启动器解析的 run_root：{context.run_root}\nworkspace：{context.workspace}\n"
                  + "\nI/O 基于 domain_agent_io_contract.md v1.4（domain/slot 字段合并形）；domain='kernel' 即路由键。")
            return 0
        elif args.command == "aisbench-prepare":
            from .aisbench import prepare as prepare_aisbench
            output = prepare_aisbench(context, args.sequence, args.overlay)
        elif args.command == "aisbench-collect":
            from .aisbench import collect as collect_aisbench
            output = collect_aisbench(context, args.sequence)
        elif args.command == "track-source":
            output = track_source(context, args.source_dir)
        elif args.command == "workflow-evaluate":
            from .model_loop import evaluate_model_loop
            prediction = None
            if args.estimate_seconds is not None:
                from .budget import estimate
                prediction = estimate(context, args.next_candidate_id, args.estimate_seconds,
                                      args.exit_seconds, args.estimate_evidence)
            output = evaluate_model_loop(context, next_estimate=prediction)
            code = 2 if output["action"] == "blocked" else 0
        elif args.command == "workflow-handoff":
            from .model_loop import request_handoff
            output = request_handoff(context, args.reason, args.evidence)
            code = 2 if output["action"] == "blocked" else 0
        elif args.command == "runtime-capture":
            from .runtime_install import capture_runtime
            output = capture_runtime(context, args.file)
        elif args.command == "kernel-config":
            from .config import load_config
            output = {k: v for k, v in load_config(context).items() if k != "brief"}
        elif args.command == "knowledge-search":
            from .contracts import read_json
            from .knowledge import search_knowledge
            output = search_knowledge(context, read_json(context.writable(args.request)))
        elif args.command == "operator-start":
            from .model_loop import start_operator
            output = start_operator(context, args.candidate_id)
        elif args.command in {"operator-finish", "operator-abort"}:
            from .model_loop import finish_operator
            output = finish_operator(context, args.trial, json.loads(args.model_rounds), aborted=args.command == "operator-abort")
        elif args.command == "cann-source-check":
            from .config import check_cann_source
            output = check_cann_source(context, args.repo, args.branch)
        elif args.command == "checkpoint":
            output = complete_round(context, args.round, args.decision, args.summary, args.evidence)
        elif args.command == "prepare":
            output = prepare(context, args.context)
        elif args.command == "inspect-targets":
            if not args.allow_execution:
                raise ContractError("target probes require --allow-execution")
            from .targets import inspect_targets
            output = inspect_targets(context, context.plan(args.context))
        elif args.command == "fetch-source":
            if not args.allow_execution:
                raise ContractError("source export requires --allow-execution")
            from .targets import fetch_source
            output = fetch_source(context, context.plan(args.context), args.target)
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
        elif args.command.startswith("source-"):
            if args.command == "source-init":
                from .runtime_install import capture_plan
                capture_plan(context, {"files": args.files})
                history = SourceGit(context, args.source_dir, args.files)
                commit = history.init()
            else:
                history = SourceGit.open(context)
                if args.command == "source-attempt":
                    commit = history.attempt(args.label)
                elif args.command == "source-accept":
                    commit = history.accept(args.label)
                elif args.command == "source-restore":
                    commit = history.restore_selected(args.label)
                else:
                    commit = history.restore(BEST, rejected=args.label)
            output = {"repo": str(history.repo), "commit": commit, "best_commit": history.oid(BEST)}
        elif args.command == "deliver":
            output = deliver(context, args.context, args.label, summary=args.summary,
                             rationale=args.rationale, expected_metric=args.expected_metric,
                             expected_delta_pct=args.expected_delta_pct, conditions=args.conditions,
                             confidence=args.confidence, status=args.status,
                             turns_used=args.turns_used, runtime=args.runtime,
                             claimed_latency=_claimed_latency(args),
                             claimed_throughput=_claimed_throughput(args),
                             round_latency=_json_arg(args, "round_latency"))
        elif args.command == "negative-result":
            output = negative_result(context, status=args.status, detail=args.detail,
                                     turns_used=args.turns_used, runtime=args.runtime,
                                     budget_exhausted=args.budget_exhausted,
                                     claimed_latency=_claimed_latency(args),
                                     claimed_throughput=_claimed_throughput(args),
                                     round_latency=_json_arg(args, "round_latency"))
        else:
            output = inspect_output(context)
            code = 0 if output["structurally_readable"] else 1
        print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))
        return code
    except (ContractError, OSError, ValueError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2
