"""五查（世界重推导，v7 S2a）：每 tick 头部把世界重查一遍，落 state/world_checks.json。

设计律＝**采集一个 tick 一次，判定按需读产物**（与 state/health.json、
state/effective_reconcile.json 同一条纪律）：IO 归采集侧，decide_next_phase
保持纯函数、判定可离线重放。本模块只写快照、不做迁移；唯一的判定消费是
查3 的「端口被他人占」——经 freeze 落 ``port_held_by_other``，由
decide_next_phase 预相位段读出 BLOCKED_ENV（可解除停车：误判代价＝人工
解锁，非 run 死亡）。

五项内容与既有判定面的关系（不重复造键，查1/查4 的判定面维持原键）：

1. **服务进程** —— baseline/serve.pid 的 pid 与活性。判定面已有
   ``service_healthy``（协调器注入），本查只入快照供排障。
2. **DB 在飞** —— 校准刚判过的僵死在飞任务（``ReconcileReport.failed_tasks``）。
   判定者是 Reconciler（``_fail_dead_tasks`` 每 tick 收尸），本查只转记可见性。
3. **卡与端口** —— 卡面复用 :func:`executors.probe.probe_cards`（S1-8 刀A，
   解析单源 :func:`state.health.parse_npu_smi`）；端口面复用
   :func:`executors.probe.port_bind_available`（S2a 起 env._port_available
   委托同一份＝单源）。``held_by_other`` 在**采集侧**判定：绑定失败 × 本 run
   持有者不活——pid 活性是 IO，判定须读旗标而非现查。持有者判活用 **pid
   活性**而非 service_healthy：vllm 冷加载约 5 分钟，这段里端口已被我们自己
   的进程绑住而健康检查尚未通过，按健康判会把冷启动误判成「被他人占」而
   误停车。operator_only 模式不起服，端口面整面不探（连绑定探测都不做）。
4. **树账** —— state/effective_reconcile.json 的 status（可见性）。判定面已有
   ``effective_undecidable``，本查不重复落判定键。
5. **预算** —— run 截止时刻的对账事实（deadline_set/exhausted/remaining_sec）。
   **停机语义留在 run() 顶既有的 budget_exhausted**（行为等价门：本模块不另开
   第二停机路径——run() 每 tick 前已查过，tick 内再加一道只是重复记账）。
6. **token** —— token 计量与预算的对账事实（spent/effective/remaining/
   exhausted/scope/meter_error）；每 tick 顺带跑一次计量器增量刷新。纯
   观察，停牌语义同样不在此处开执行面。

fail-soft：每查独立守卫，任一查抛异常只记该查的 ``error``，整份报告永远
可写可读；快照写盘失败＝本 tick 无快照＝freeze 键缺席＝门 inert。两处
fail-open 是刻意的（探针故障≠世界故障，故不拦）：

* 卡面探不到（npu-smi 不在 PATH／执行异常／解析不出器件）＝ ``available=False``
  ＋reason，**不拦判定**——与 health_unknown 同纪律（开发机无 npu-smi）；
* 服务面自身失明（查1 抛异常）时端口门**不点火**：无法排除「端口是我们
  自己的进程绑住的」，据此刻意停车会把探针故障伪装成世界故障。

C4（additive 演进，谓词冻结规范 §4）：老 run 无此件＝freeze 不落新键＝新门
inert，行为与装前一致；replay 读的是事件里记录的 predicate_inputs，更不受
影响。
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

from tuner.executors.probe import port_bind_available, probe_cards
from tuner.state.artifacts import atomic_write_json
from tuner.state.reconcile import (
    EFFECTIVE_RECONCILE_REL_PATH,
    ReconcileReport,
    _pid_alive,
)

__all__ = ["WORLD_CHECKS_REL_PATH", "run_world_checks"]

# 五查快照的落点（覆盖写：每 tick 一份最新世界；历史趋势不是五查的判定面）
WORLD_CHECKS_REL_PATH = "state/world_checks.json"

# 端口与服务探针只根据是否已让渡资源决定。


def _now_iso() -> str:
    """出：当前 UTC 时刻（ISO 形态——全仓账本时间戳同一形态）。"""
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path) -> dict[str, Any] | None:
    """出：路径上的 JSON 对象；缺席／坏格式／非对象时为 None（不猜）。"""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _guard(check: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """单查守卫：这一查抛了只记 ``error``，不拖垮其余查与整份报告。

    与 Reconciler 的逐规则守卫同款：五查彼此独立，一条失明不该让另外四条
    也看不见（那会把探针故障放大成「世界整体不可知」）。
    """
    try:
        return check()
    except Exception as exc:  # noqa: BLE001 - 探针故障≠世界故障，见模块 docstring
        return {"error": f"{type(exc).__name__}: {exc}"}


def _check_service(
    run_dir: Path, pid_alive: Callable[[int], bool]
) -> dict[str, Any]:
    """查1：本 run 服务进程的 pid 与活性（判定面＝既有 service_healthy，此处只入快照）。

    活性来源按"谁是此刻的服务"选，而不是按"哪个登记文件先读到"选：

    * 多目标 deployment registry 处于 running/ready → 它；
    * 否则看 AISBench 起服的登记（``a/<task>/service.json``）——**旧
      deployment registry 已 stopped 也不能遮住它**（真机实锤：FINAL_BENCH
      的 ``on_idle=keep_service`` 留下 AISBench 服务占着 18080，而 baseline
      遗留的 deployment registry 是 stopped；旧逻辑在这里早退，端口面看不到
      "本 run 自己的活服务"，把自家端口判成外人占用）；
    * 都没有才回落到旧单机 ``baseline/serve.pid``。

    登记在不在（记录文件）与活不活（marker 进程组／endpoint 健康）是两个
    事实，调用方各取所需：``alive`` 只回答"此刻它还活着吗"。
    """
    from domain_agents.common.model_service import DeploymentManager
    from tuner.resources.aisbench_process import marked_groups
    from tuner.resources.service import aisbench_service_record

    manager = DeploymentManager(run_dir / "baseline/deployment")
    deployment_state: str | None = None
    receipts: dict[str, Any] = {}
    if manager.read():
        state = manager.status()
        deployment_state = state["state"]
        receipts = state.get("receipts", {})
        if deployment_state in {"running", "ready"}:
            return {"pid": None, "alive": True,
                    "deployment_state": deployment_state, "receipts": receipts}
    if (record := aisbench_service_record(run_dir)) is not None:
        runtime, service = record
        endpoint = str(service.get("endpoint") or "")
        health_path = str(service.get("health_path") or "/v1/models")
        try:
            parsed = urlsplit(endpoint)
            port = parsed.port if parsed.hostname else None
        except (TypeError, ValueError):
            port = None
        groups = marked_groups(runtime.name) if port is not None else set()
        face: dict[str, Any] = {
            "pid": None,
            "alive": bool(groups),
            "aisbench_task_id": runtime.name,
            "endpoint_port": port,
            # endpoint 只作诊断与"端口归属复核"的原料：本查不做健康探针
            # （每 tick 探一次会给死登记白付超时），复核只在查3 绑定失败时做。
            "endpoint": endpoint,
            "health_path": health_path,
        }
        if deployment_state is not None:
            face["deployment_state"] = deployment_state
            face["receipts"] = receipts
        return face
    if deployment_state is not None:
        return {"pid": None, "alive": False,
                "deployment_state": deployment_state, "receipts": receipts}
    try:
        pid = int((run_dir / "baseline" / "serve.pid").read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        pid = None  # 无 PID 文件／读不了＝无持有者（不是「死了」）
    return {"pid": pid, "alive": None if pid is None else bool(pid_alive(pid))}


def _endpoint_alive(endpoint: str, health_path: str) -> bool:
    """入：``service.json`` 的 endpoint／health_path。出：健康探针是否 200。

    AISBench 绑容器 IP 而非 loopback，按登记 endpoint 探；探针故障一律
    False（调用方只把它当"活性兜底"，探不到不等于服务活）。
    """
    if not endpoint.startswith(("http://", "https://")) or not health_path.startswith("/"):
        return False
    try:
        from tuner.resources.http import get_ok

        return bool(get_ok(f"{endpoint.rstrip('/')}{health_path}", timeout_sec=3.0))
    except Exception:  # noqa: BLE001 — 探针故障≠服务活
        return False


def _check_inflight(reconcile_report: ReconcileReport | None) -> dict[str, Any]:
    """查2：校准刚判过的僵死在飞任务（判定者＝Reconciler，此处只转记可见性）。"""
    dead = list(getattr(reconcile_report, "failed_tasks", None) or [])
    return {"dead_failed": dead}


def _check_cards(runner: Any, run_dir: Path | None = None) -> dict[str, Any]:
    """查3 卡面：复用刀A probe_cards（fail-soft 全枚举在彼处已钉）。"""
    resolved = _read_json(run_dir / "baseline/resolved.json") if run_dir is not None else None
    if resolved and resolved.get("deployment") is not None:
        from domain_agents.common.model_service import DeploymentManager
        from tuner.state.health import parse_npu_smi
        snapshot = DeploymentManager(run_dir / "baseline/deployment-probes").probe(resolved["deployment"])
        rows, nodes = [], {}
        for node in snapshot["deployment"]["nodes"]:
            if not node["cards"]:
                continue
            devices = parse_npu_smi(snapshot["nodes"][node["id"]].get("npu_smi", ""))
            mapping = dict(zip(node["runtime_device_ids"], node["cards"]))
            devices = [{**d, "id": mapping[d.get("phy_id", d["id"])], "host": node["host"], "node": node["id"]}
                       for d in devices if d.get("phy_id", d["id"]) in mapping]
            nodes[node["id"]] = {"available": len(devices) == len(mapping), "devices": devices, "count": len(devices)}
            rows.extend(devices)
        return {"available": all(n["available"] for n in nodes.values()), "devices": rows,
                "count": len(rows), "nodes": nodes, "reason": None if rows else "target NPU state unavailable"}
    return dict(probe_cards(runner=runner))


def _check_port(
    run_dir: Path, *, service_expected: bool, holder_alive: bool | None,
    service: dict[str, Any],
) -> dict[str, Any]:
    """查3 端口面：绑定失败 × 本 run 持有者不活 ＝ 他人占。

    ``holder_alive`` 为 None 表示无 serve.pid（服务从未起／已释放）——无人
    持有而被绑失败，照样是他人占（yk 撞车主场景）。服务面失明时调用方传
    True（无法排除自持＝不点火，fail-open）。
    """
    face: dict[str, Any] = {
        "port": None,
        "service_expected": service_expected,
        "probed": False,
        "bindable": None,
        "held_by_other": False,
        "error": None,
    }
    try:
        port_no = int((_read_json(run_dir / "baseline" / "resolved.json") or {}).get("port"))
    except (TypeError, ValueError):
        return face  # 解析不出端口号：不探（probed=False），不猜
    face["port"] = port_no
    if not service_expected:
        return face
    # A live AISBench task only accounts for its registered endpoint port.
    if "aisbench_task_id" in service and service.get("endpoint_port") != port_no:
        holder_alive = False
    resolved = _read_json(run_dir / "baseline/resolved.json") or {}
    if resolved.get("deployment") is not None:
        from domain_agents.common.model_service import DeploymentManager
        if holder_alive:
            face.update(probed=True, bindable=False, held_by_other=False)
            return face
        snapshot = DeploymentManager(run_dir / "baseline/deployment-probes").probe(resolved["deployment"])
        face.update(probed=True, bindable=all(all(n["ports"].values()) for n in snapshot["nodes"].values()))
        face["held_by_other"] = not face["bindable"]
        face["nodes"] = snapshot["nodes"]
        return face
    face["probed"] = True
    try:
        face["bindable"] = bool(port_bind_available(port_no))
    except Exception as exc:  # noqa: BLE001 - 探不到≠被占（fail-open）
        face["error"] = f"{type(exc).__name__}: {exc}"
        return face
    if face["bindable"] is False:
        owned = holder_alive is True
        # AISBench 部署的进程组未必带 CLI execution marker（marker 组为空），
        # 但登记 endpoint 同端口且健康 → 仍判"本 run 持有"。只在绑定失败时
        # 做这一次探针（不每 tick 白付超时）。
        if (not owned and service.get("aisbench_task_id")
                and service.get("endpoint_port") == port_no):
            if _endpoint_alive(str(service.get("endpoint") or ""),
                               str(service.get("health_path") or "/v1/models")):
                owned = True
                face["aisbench_owned"] = service["aisbench_task_id"]
        face["held_by_other"] = not owned
    return face


def _check_tree(run_dir: Path) -> dict[str, Any]:
    """查4：生效态对账结论的可见性（判定面＝既有 effective_undecidable）。"""
    data = _read_json(run_dir / EFFECTIVE_RECONCILE_REL_PATH)
    return {"effective_status": None if data is None else data.get("status")}


def _check_budget(deadline: float | None, now: float) -> dict[str, Any]:
    """查5：预算对账事实。停机语义在 run() 顶（见模块 docstring），此处只记账。"""
    return {
        "deadline_set": deadline is not None,
        "exhausted": deadline is not None and now > deadline,
        "remaining_sec": None
        if deadline is None
        else round(max(0.0, deadline - now), 3),
    }


def _check_token(run_dir: Path) -> dict[str, Any]:
    """查6：token 计量与预算对账。只记观察事实，不终止任何角色。

    每 tick 顺带跑一次计量器增量刷新（幂等、fail-open：读错只落
    ``meter_error``）——world_checks 是「一个 tick 一次」的自然挂点，collect
    轮询步进内的刷新提供更细粒度；本查再读刷新后的账面。停牌语义与
    「查5 停机语义留在 run() 顶」同纪律，不在此处另开执行面。
    """
    from tuner import token_meter

    usage = token_meter.refresh(run_dir)
    budget = usage.get("budget") or {}
    return {
        "spent_tokens": budget.get("spent_tokens"),
        "effective_tokens": budget.get("effective_tokens"),
        "remaining_tokens": budget.get("remaining_tokens"),
        "exhausted": budget.get("exhausted"),
        "accounting_scope": usage.get("accounting_scope"),
        "meter_error": usage.get("meter_error"),
        "updated_at": usage.get("updated_at"),
    }


def run_world_checks(
    run_dir: Path,
    *,
    intent_mode: str = "full_loop",
    reconcile_report: ReconcileReport | None = None,
    deadline: float | None = None,
    leased_handoff_active: bool = False,
    runner: Any = None,
    monotonic: Callable[[], float] | None = None,
    pid_alive: Callable[[int], bool] | None = None,
) -> dict[str, Any]:
    """跑一遍五查并覆盖写 ``state/world_checks.json``。出：本次快照。

    入：``run_dir`` run 目录；``intent_mode`` run 的记录模式；
    ``reconcile_report`` 本 tick 的校准报告（查2 的事实源）；
    ``deadline`` run 截止时刻（``time.monotonic`` 基准，查5 的事实源）；
    ``leased_handoff_active`` 是否处于租借让渡窗口，此时脊柱服务已停，
    端口可能由当前 agent 合法占用，故不作端口占用判断。

    ``runner``／``monotonic``／``pid_alive`` 未注入即真实现（npu-smi 子进程、
    单调钟、进程活性探测）——与 Reconciler 同款的测试注入面，不是生产开关：
    生产路径永远走缺省真实现。
    """
    pid_alive = pid_alive or _pid_alive
    now = (monotonic or time.monotonic)()
    service_expected = not leased_handoff_active

    service = _guard(lambda: _check_service(run_dir, pid_alive))
    if "error" in service:
        # 服务面失明（探针故障≠世界故障）：按「无法排除是我们持有」处理，
        # 端口门不点火——fail-open 与「探不到卡不拦」同一口径
        holder_alive: bool | None = True
    else:
        holder_alive = service.get("alive")

    report: dict[str, Any] = {
        "checked_at": _now_iso(),
        "intent_mode": intent_mode,
        "leased_handoff_active": leased_handoff_active,
        "service": service,
        "inflight": _guard(lambda: _check_inflight(reconcile_report)),
        "cards": _guard(lambda: _check_cards(runner, run_dir)),
        "port": _guard(
            lambda: _check_port(
                run_dir,
                service_expected=service_expected,
                holder_alive=holder_alive,
                service=service,
            )
        ),
        "tree": _guard(lambda: _check_tree(run_dir)),
        "budget": _guard(lambda: _check_budget(deadline, now)),
        "token": _guard(lambda: _check_token(run_dir)),
    }
    try:
        path = run_dir / WORLD_CHECKS_REL_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(path, report)
    except OSError:
        # fail-open：写不下去＝本 tick 无快照＝freeze 键缺席＝门 inert
        pass
    return report
