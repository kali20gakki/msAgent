"""Run 级 token 预算控制面（可变账——与冻结的轮次/时间计划刻意分离）。

轮次/时间预算走 ``state/budget-plan.json`` 的冻结纪律（配置漂移即报错，
``tuner/budget.py``）。token 预算按设计是**用户控制面**：单写者是编排器
进程，文件从第一天起就带 ``amendments`` 修订链（P3 的 ``resume
--token-budget`` 落地时启用），P1 只在 run 启动时写一次、此后幂等只读。

不设预算（CLI/YAML 都没有）＝不写文件：计量照跑（消耗统计与预算正交），
``token-usage.json`` 的 budget 面为 null。
"""

from __future__ import annotations

import time
from pathlib import Path

from tuner.state.artifacts import atomic_write_json

BUDGET = "state/token-budget.json"
VERSION = 1


def _read(path: Path) -> dict | None:
    import json

    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve(resolved: dict, params: dict) -> tuple[int | None, str]:
    """出：``(total_tokens, metric)``。CLI（params）覆盖 YAML（resolved）。

    ``total_tokens`` 只收正整数（与 ``--total-rounds`` 的 ``positive_int``
    同口径）；``token_budget:`` 段写成 YAML null 是合法的「显式不设」。

    metric 口径（2026-12-09 用户裁定：**缓存 token 不折算**，raw 1:1 进总量）：
    ``total``（缺省）＝input+output+thinking+cache 写入+cache 读，全字段
    原样计数、无任何权重——「消耗了多少 token」就是字面意义的全部流量；
    ``io``＝不计 cache 读（约束新工作量的视角，需要时显式配置）。
    """
    section = resolved.get("token_budget") if isinstance(resolved.get("token_budget"), dict) else {}
    raw_metric = section.get("metric", "total")
    if raw_metric not in ("io", "total"):
        raise ValueError(f"token_budget.metric 只接受 io/total,实际为 {raw_metric!r}")
    total = params.get("token_budget")
    if total is None:
        total = section.get("total_tokens")
    if total is None:
        return None, raw_metric
    if isinstance(total, bool) or not isinstance(total, int) or total <= 0:
        raise ValueError(f"token_budget.total_tokens 应为正整数，实际为 {total!r}")
    return int(total), raw_metric


def effective_total(resolved: dict, params: dict) -> int | None:
    """出：生效的总 token 预算（None＝不限）。"""
    return _resolve(resolved, params)[0]


def ensure(run_dir: Path, resolved: dict, params: dict, *, now: float | None = None) -> dict | None:
    """run 启动时落预算账（幂等：已存在则以既有账为准——P1 不开修订门）。

    出：生效的预算账（无预算时 None，不落文件）。盘上已有账而本次配置又给了
    不同值时不报错、不改账——resume 沿用原预算，与时间预算同语义；
    修订（amendment）走 P3 的显式门，不在这里悄悄变。
    """
    run_dir = Path(run_dir)
    path = run_dir / BUDGET
    existing = _read(path)
    if existing is not None:
        return existing
    total, metric = _resolve(resolved, params)
    if total is None:
        return None
    budget = {
        "version": VERSION,
        "total_tokens": total,
        "effective_tokens": total,
        "metric": metric,
        "created_epoch": time.time() if now is None else now,
        "amendments": [],
    }
    atomic_write_json(path, budget)
    return budget


def read(run_dir: Path) -> dict | None:
    """出：盘上的预算账（无＝None）。读方（meter/展示）只经此处取数。"""
    return _read(Path(run_dir) / BUDGET)
