"""Run 级 token 预算控制面（可变账——与冻结的轮次/时间计划刻意分离）。

轮次/时间预算走 ``state/budget-plan.json`` 的冻结纪律（配置漂移即报错，
``tuner/budget.py``）。token 预算按设计是**用户控制面**：单写者是编排器
进程，run 启动时写一次、此后幂等只读；停泊态的修订（``resume
--token-budget``）经 ``amendments`` 链落账。

不设预算（CLI/YAML 都没有）＝不写文件：计量照跑（消耗统计与预算正交），
``token-usage.json`` 的 budget 面为 null。
"""

from __future__ import annotations

import time
from pathlib import Path

from tuner.state.artifacts import atomic_write_json


def _iso(now: float | None = None) -> str:
    from datetime import UTC, datetime
    return datetime.fromtimestamp(time.time() if now is None else now, UTC).isoformat()


BUDGET = "state/token-budget.json"
VERSION = 1


def _read(path: Path) -> dict | None:
    import json

    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _token_count(value) -> int | None:
    """出:token 数;支持单位后缀 k/m(不区分大小写,"30k"/"2M")与纯整数。

    非法形态(bool/负数/未知单位/非数字)返回 None——调用方统一报错。
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, str):
        text = value.strip()
        scale = 1
        if text and text[-1].lower() in ("k", "m"):
            scale = 1_000 if text[-1].lower() == "k" else 1_000_000
            text = text[:-1]
        if text.isdigit() and int(text) * scale > 0:
            return int(text) * scale
    return None


def _resolve(resolved: dict, params: dict) -> tuple[int | None, str]:
    """出：``(total_tokens, metric)``。CLI（params）覆盖 YAML（resolved）。

    ``total_tokens`` 收正整数或带单位写法（``k``/``m`` 不区分大小写——
    ``30k``＝30,000、``2M``＝2,000,000,与 CLI ``--token-budget`` 同规则）；
    ``token_budget:`` 段写成 YAML null 是合法的「显式不设」。

    metric 口径（**缓存 token 不折算**，raw 1:1 进总量）：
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
    count = _token_count(total)
    if count is None:
        raise ValueError(
            f"token_budget.total_tokens 应为正整数（可带 k/m 单位，如 30k、2M），实际为 {total!r}")
    return count, raw_metric


def effective_total(resolved: dict, params: dict) -> int | None:
    """出：生效的总 token 预算（None＝不限）。"""
    return _resolve(resolved, params)[0]


def ensure(run_dir: Path, resolved: dict, params: dict, *, now: float | None = None) -> dict | None:
    """run 启动时落预算账（幂等：已存在则以既有账为准）。

    出：生效的预算账（无预算时 None，不落文件）。盘上已有账而本次配置又给了
    不同值时不报错、不改账——resume 沿用原预算，与时间预算同语义；
    修订（amendment）走 amend 的显式门，不在这里悄悄变。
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
        "created_at": _iso(now),
        "amendments": [],
    }
    atomic_write_json(path, budget)
    return budget


def read(run_dir: Path) -> dict | None:
    """出：盘上的预算账（无＝None）。读方（meter/展示）只经此处取数。"""
    return _read(Path(run_dir) / BUDGET)


# 允许修订的 run 停泊态:stop_reason 在这些值时 --token-budget 修订可落。
# running 在场=活驱动在跑,修订被拒(单写者纪律——账只有一个编排器写)。
AMENDABLE_STOP_REASONS = frozenset({
    "budget_exhausted",  # token/时间预算停泊的主形态
    "stopped",           # 人工硬停
    "paused",            # 暂停
    "blocked",           # 阻塞待处置(改预算后 --unblock 续)
    "crashed",           # 崩溃收口
    "stalled",
    "tick_limit",
    "closed",            # 收口后改预算=给「重开额度」留的口子(配 resume 从 CLOSE 段续)
})


def amend(run_dir: Path, new_total, *, actor: str = "user", note: str = "",
          now: float | None = None) -> dict:
    """修订门:``resume --token-budget N`` 的落账面。

    入:``new_total`` 新总额(支持 k/m 单位,同 _token_count);调用方已校验
    run 处于停泊态(AMENDABLE_STOP_REASONS)且无活驱动。
    出:修订后的账。
    抛:``ValueError``——run 无预算账(首跑没设预算,修订无对象:先设后改)、
    非法总额。

    修订语义:``amendments`` 追加链(谁/何时/旧值/新值/说明),``effective_tokens``
    即刻翻新;剩余 = 新预算 − 已耗(meter 的 spent 下轮 refresh 自然对上)。
    拒发闸吃 ``effective_tokens``——修订落地后自动解除,这是「改预算续跑」
    的解法:不改闸,改闸读的数。
    """
    run_dir = Path(run_dir)
    path = run_dir / BUDGET
    budget = _read(path)
    if budget is None:
        raise ValueError(
            "run 未设 token 预算(resume --token-budget 的修订对象不存在);"
            "首次预算请在启动时 --token-budget 给出")
    count = _token_count(new_total)
    if count is None:
        raise ValueError(
            f"token 预算修订值应为正整数(可带 k/m 单位,如 30k、2M),实际为 {new_total!r}")
    budget["amendments"] = list(budget.get("amendments") or [])
    budget["amendments"].append({
        "at": _iso(now),
        "actor": actor,
        "old": budget.get("effective_tokens"),
        "new": count,
        "note": note,
    })
    budget["effective_tokens"] = count
    budget["amended_at"] = _iso(now)
    atomic_write_json(path, budget)
    return budget
