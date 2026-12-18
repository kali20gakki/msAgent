"""状态机 CLI：status / check / next / abort / resume。

Agent 只需 4 个命令（resume 供宿主 launcher 与断点续跑使用）：

    python -m domain_agents.kernel.state status  --workspace <ws>
    python -m domain_agents.kernel.state check   --workspace <ws> [--brief brief.json]
    python -m domain_agents.kernel.state next    --workspace <ws> --to <plan|implement|verify|deliver> [--brief b]
    python -m domain_agents.kernel.state abort   --workspace <ws> --reason "<原因>" [--brief b]
    python -m domain_agents.kernel.state resume  --workspace <ws> [--brief b]

退出码：0=成功；1=校验错误（逐字段错误清单）；2=用法/契约错误。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..contracts import ContractError, read_json
from .engine import Engine


def _engine(args) -> Engine:
    brief = read_json(Path(args.brief)) if getattr(args, "brief", None) else None
    return Engine(Path(args.workspace), brief, e2e_reserve_s=getattr(args, "e2e_reserve_s", 900.0))


def _emit(payload: dict) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="domain_agents.kernel.state",
                                     description="Kernel 声明式状态机（status/check/next/abort/resume）")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("status", "check", "next", "abort", "resume"):
        child = sub.add_parser(name)
        child.add_argument("--workspace", required=True)
        child.add_argument("--brief", default=None, help="委任状 JSON（基线、预算信息与 deliver/abort 外层门禁）")
        child.add_argument("--e2e-reserve-s", type=float, default=900.0,
                           help="末轮 E2E 时间预留窗（默认 900s）")
    sub.choices["next"].add_argument("--to", required=True,
                                     choices=["plan", "implement", "verify", "deliver", "aborted"])
    sub.choices["abort"].add_argument("--reason", default="")
    args = parser.parse_args(argv)

    try:
        engine = _engine(args)
        if args.command == "status":
            payload, code = engine.status(), 0
        elif args.command == "check":
            result = engine.check()
            payload, code = result, 0 if result["ok"] else 1
        elif args.command == "next":
            result = engine.next(args.to)
            payload, code = result, 0 if result["ok"] else 1
        elif args.command == "abort":
            result = engine.abort(args.reason)
            payload, code = result, 0 if result["ok"] else 1
        else:
            payload, code = engine.resume(), 0
    except ContractError as exc:
        payload, code = {"ok": False, "errors": [{"field": "<engine>", "location": str(exc)}]}, 2
    _emit(payload)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
