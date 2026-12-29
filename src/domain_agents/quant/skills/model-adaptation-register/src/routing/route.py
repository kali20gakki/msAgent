#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""选边脚本：把"哪条边该走"从 agent 手里收回到流程里。

引擎只把**已通过门禁的边**（admissible）交进来，本脚本在候选里按优先级选一条。
每个状态下面的顺序即语义优先级——前面的边可用时不会被后面的边抢走：

    REUSE   : reuse_done > needs_base
    BASE    : base_ok > base_retry > base_fail
    CALIB   : calib_ok > calib_skip > calib_retry > calib_fail
    UNPACK  : unpack_ok > unpack_skip > unpack_retry > unpack_fail
    SMOOTH  : smooth_ok > smooth_skip > smooth_retry > smooth_fail
    ROTATE  : rotate_ok > rotate_skip > rotate_retry > rotate_fail
    EP      : ep_ok > ep_skip > ep_retry > ep_fail
    SUMMARY : summary_pass > summary_retry > summary_fail
"""

import json
import sys

PRIORITY = {
    "REUSE": ["reuse_done", "needs_base"],
    "BASE": ["base_ok", "base_retry", "base_fail"],
    "CALIB": ["calib_ok", "calib_skip", "calib_retry", "calib_fail"],
    "UNPACK": ["unpack_ok", "unpack_skip", "unpack_retry", "unpack_fail"],
    "SMOOTH": ["smooth_ok", "smooth_skip", "smooth_retry", "smooth_fail"],
    "ROTATE": ["rotate_ok", "rotate_skip", "rotate_retry", "rotate_fail"],
    "EP": ["ep_ok", "ep_skip", "ep_retry", "ep_fail"],
    "SUMMARY": ["summary_pass", "summary_retry", "summary_fail"],
}


def main():
    payload = json.load(sys.stdin)
    state = payload.get("state") or {}
    st = state.get("state") or ""
    admissible = payload.get("admissible") or []
    edges = [e.get("edge") for e in admissible]

    order = PRIORITY.get(st) or []
    ranked = [e for e in order if e in edges] + [e for e in edges if e not in order]

    if not ranked:
        print(json.dumps({"edge": None, "reason": "no admissible edge"}, ensure_ascii=False))
        return 0

    edge = ranked[0]
    gates = {e.get("edge"): e.get("gate") for e in admissible}
    print(
        json.dumps(
            {
                "edge": edge,
                "reason": "priority pick: {} (admissible={})".format(edge, edges),
                "verdict": {"state": st, "edge": edge, "gate": gates.get(edge), "admissible": edges},
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
