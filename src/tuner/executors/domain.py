"""域代理的调起与回收执行器（SB2-3：契约 §3.1 调用与回收工程纪律）。

**定位**：``domain.spawn``／``domain.collect`` 两个确定性动作——域轮的进程面。
两个动作按 ``slot`` 派发，KERNEL 与其他域共用同一进程和收账机制。
brief 的装配（:mod:`~tuner.domains.brief`）与回账验账
（:mod:`~tuner.domains.verify`）是纯函数面；本模块把它们
接到真实进程上：

* **spawn**（发车）：三闸 → brief 落盘（生成器纯装配、本执行器单点写盘——
  生成与交付分离）→ argv 占位替换 → env 注入（自停预算/收割标记/归因标记/
  租借设备面）→ 脱管子进程（新进程组、stdio 落工作区文件）→ spawn.json
  记账（跨重启的挂钩）。
* **collect**（收账）：读盘上事实（brief/spawn.json/result.json）→ 有界轮询
  → 等待角色真正退出 → 验证收账／报告崩溃 → REAP 收割遗留。

**预算采用协作收尾**：新任务通过 process.budget_control 传递固定轮次／时间
上限。角色内部判停、保存与总结；collect 不因租约、时间或轮数到期发送 TERM/KILL。
角色仍活着（包括已经写出 result 但仍在总结／审核）就返回 still_running，继续等待。
旧 env 自停提示仍透传给尚未接入的模块；显式用户取消和真实崩溃清理沿用原入口。

stdio 落 **工作区文件**不落管道（契约原文「临时文件」的要点是不落管道——
被杀进程握着管道会把 wait 拖住；落工作区比落临时目录多一层排障证据，
同一目的的加强而非偏离）。

**发车前三闸**（§3.1-2）：

* ①崩溃恢复优先——盘上已有 result.json（上次被杀遗留）**不盲目重跑**：
  spawn 直接返回 ``already_finished``，收账归 collect（验账过不过另判）；
* ②卡忙检查——租借型按 grant 卡集探 HBM 占用（判据与 skill 线自动选卡
  同源：占用超 :data:`FREE_CARD_THRESHOLD_MB`＝忙），忙＝``gpus_busy_at_handoff``
  跳过域轮；探不出（npu-smi 缺席/格式不认）＝警告后继续（GEAK 态度，
  §3.2-2「无法确认占用＝unverified 警告后继续」）；
* ③预算门——租约小于域类型最小可跑窗＝不发车保收尾窗（可支配余量的
  裁定归机器层，此处按传入值复核下限）。

**僵尸收割**（§3.1-3）：spawn 打 REAP 标记（uuid env），collect 终态返回时
按标记收割——插件 daemonize 出自己进程组的子孙（「however it detached」）
靠 /proc 环境面扫描收；Windows 无 /proc，树杀盖直系、脱管孙进程收不到
（照录局限；部署目标是 Linux 容器）。

**LLM 归因注入**（§3.1-4）：``TUNER_COMPONENT``＝``domain:<slot>:cM-rN``
——全链唯一注入点，黑盒内 claude CLI 的花费按此归因到域轮。

**§3.2 租借序列的分工**：让渡（停自家 serve→排干验零→世界态→spawn）与
收回（REAP→排干→复原→起服终审）是**机器层**（子状态机）编排的动作链，
本模块只提供 spawn/collect 原语与忙卡探针——服务停起走既有
:mod:`~tuner.resources.service` 面，不在此重造。

**派发纪律**：``domain.spawn``／``domain.collect`` 都声明 ``side_effects``
（spawn 起进程、collect 会收队收割——幂等复用对它们不成立；collect 的
幂等键不随轮询变化而结论随时间变，复用＝拿首次轮询的 ``still_running``
钉死后续所有轮询）。机器层派发时必须带上，本模块的文档与子状态机
（⑦）的派发面同一条纪律。
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Sequence

from tuner.domains.brief import domain_round_dir, kernel_round_dir
from tuner.domains.handoff import validate_domain_brief
from tuner.domains.registry import (
    BRIEF_PLACEHOLDER,
    PYTHON_PLACEHOLDER,
)
from tuner.domains.result import load_result_proposals
from tuner.domains.verify import verify_domain_result
from tuner.executors.base import (
    ERROR_CONTRACT,
    ERROR_ENVIRONMENT,
    ERROR_GATEWAY_TRANSIENT,
    ERROR_SCRIPT,
    ExecutorDeps,
    artifact,
    failed,
    succeeded,
)
from tuner.phases import model as pm
from tuner.state.agent_runtime import refresh, record_slot
from tuner.state.health import parse_npu_smi
from tuner.state.reconcile import _pid_alive
from tuner.tasks.model import RunnerContext, TaskResult

__all__ = [
    "ENV_COMPONENT",
    "ENV_REAP_MARK",
    "ENV_SELF_STOP_S",
    "FLUSH_GRACE_S",
    "FREE_CARD_THRESHOLD_MB",
    "KILL_GRACE_S",
    "POLL_INTERVAL_S",
    "DEFAULT_COLLECT_MAX_WAIT_S",
    "RUN_ROOT_PLACEHOLDER",
    "busy_cards_from_smi",
    "check_cards_busy",
    "collect",
    "reap_by_mark",
    "register",
    "resolve_invocation",
    "spawn",
    "spawn_env_table",
    "wait_cards_free",
]

# 兼容旧调用方导入，已不用于计算执行时限。
FLUSH_GRACE_S = 180
# TERM→KILL 的宽限（runner.CLEANUP_TIMEOUT_SEC 同值同义：正常收尾亚秒级，
# 60s 是给挂死现场的；结论在宽限起点已成立，宽限只影响陪等多久）
KILL_GRACE_S = 60.0
# collect 轮询步长：睡与查交替，tick 有界（max_wait 封顶）才能响应 pause/stop
POLL_INTERVAL_S = 5.0
# collect 单次任务的有界等待缺省：一个 tick 里陪插件一小段，跑不完就交还
# 机器层下 tick 再派（新任务新取号，append-only 任务行不翻旧账）
DEFAULT_COLLECT_MAX_WAIT_S = 60.0

# ── env 注入键（spawn 注入面，collect/机器层按名消费）──
# 旧域超时环境键：仅用于清除父进程继承值，不再注入。
ENV_SELF_STOP_S = "TUNER_DOMAIN_E2E_TIMEOUT_S"
# 僵尸收割标记（uuid）：collect 终态按它扫 /proc 收割脱管进程
ENV_REAP_MARK = "TUNER_DOMAIN_REAP_MARK"
# LLM 归因标记（§3.1-4 全链唯一注入点）：值＝domain:<slot>:cM-rN
ENV_COMPONENT = "TUNER_COMPONENT"

# 空闲卡判据（MB）：占用超过它＝忙。与 skill 线自动选卡同源同值
# （resolve_e2e_config.detect_free_cards 的 FREE_CARD_THRESHOLD_MB——审计档
# 「空闲卡判据 HBM ≤8192MB＋npu-smi 探测」）；解析面复用 state.health 的
# parse_npu_smi（同一份 npu-smi 表格解析器，不另立第二份）
FREE_CARD_THRESHOLD_MB = 8192

# 卡面交接的有界等待（spawn 三闸②）：上一个服务 release 后 HBM 回落有
# 几十秒延迟；等待只推迟拒绝、不放宽判据（超时仍忙→照旧拒绝）。
CARD_HANDOFF_WAIT_S = 60.0
CARD_HANDOFF_POLL_S = 5.0

# 工作区文件名（brief.result_path/result 自带约定，此处只补 spawn 侧两件）
BRIEF_FILE_NAME = "handoff_brief.json"
SPAWN_FILE_NAME = "spawn.json"
STDOUT_LOG_NAME = "spawn.stdout.log"
STDERR_LOG_NAME = "spawn.stderr.log"
# 人工硬停的来源标记（停机收队路径所写，collect 的无卷退出分支读它豁免
# 发车预算与熔断账——与 kernel 侧退出报告的 stop_source 同一条语义）
STOP_MARKER_NAME = "stopped-by.json"

# run 目录占位符（注册件 argv 模板可选携带）：需要 run 级坐标的插件
# （如 kernel agent 的 --run-root）由此拿到 run 根；不带则零行为差异
RUN_ROOT_PLACEHOLDER = "{run_root}"

# npu-smi 探测超时（health._NPU_SMI_TIMEOUT_SEC 同值）
_NPU_SMI_TIMEOUT_SEC = 20


def register(registry: Any, deps: ExecutorDeps) -> None:
    """入：``registry`` 执行器注册表、``deps`` 共用依赖。出：无（登记本模块的动作）。"""
    registry.register("domain.spawn", lambda ctx: spawn(ctx, deps))
    registry.register("domain.collect", lambda ctx: collect(ctx, deps))


# ---------------------------------------------------------------- 纯函数面


def resolve_invocation(
    invocation: Sequence[str],
    brief_path: Path,
    *,
    run_root: Path | None = None,
    python_executable: str | None = None,
) -> list[str]:
    """把 argv 模板的 ``{brief}``／``{run_root}``／``{python}`` 占位替换掉。

    入：``invocation`` 登记表的 argv 模板、``brief_path`` 本次落盘的绝对
    路径、``run_root`` run 目录绝对路径（模板带 ``{run_root}`` 占位时必给）、
    ``python_executable`` 解释器路径（模板带 ``{python}`` 占位时必给——
    调用方传 ``sys.executable`` 保证 agent 子进程与编排器同 venv 同 import 面）。
    出：可执行 argv。占位在场而替换值缺席抛 :class:`ValueError`（缺参＝
    调起即白跑，装配期拦）；``{brief}`` 缺席同样抛（唯一交付物）。
    """
    argv = [str(a) for a in invocation]
    if not any(BRIEF_PLACEHOLDER in a for a in argv):
        raise ValueError(
            f"invocation 缺少 {BRIEF_PLACEHOLDER} 占位——brief 是唯一交付物，"
            "插件收不到委任状＝调起即白跑（登记表装配时已拦，此处兜底）"
        )
    if any(RUN_ROOT_PLACEHOLDER in a for a in argv):
        if run_root is None:
            raise ValueError(
                f"invocation 带 {RUN_ROOT_PLACEHOLDER} 占位但没有 run_root 可替换"
                "——核对派发面后重派"
            )
        argv = [a.replace(RUN_ROOT_PLACEHOLDER, str(run_root)) for a in argv]
    if any(PYTHON_PLACEHOLDER in a for a in argv):
        if python_executable is None:
            raise ValueError(
                f"invocation 带 {PYTHON_PLACEHOLDER} 占位但没有解释器可替换"
                "——核对派发面后重派"
            )
        argv = [a.replace(PYTHON_PLACEHOLDER, python_executable) for a in argv]
    return [a.replace(BRIEF_PLACEHOLDER, str(brief_path)) for a in argv]


def _tuner_import_root() -> str:
    """出：父进程 ``tuner`` 包所在的目录（即把它挂上 sys.path 的那个根）。

    解析不出（包位置异常/命名空间包）＝空串，调用方据此跳过注入——探不出
    不拦发车（与其他探测面同款降级纪律）。
    """
    import tuner

    locations = list(getattr(tuner, "__path__", []) or [])
    if not locations:
        return ""
    return str(Path(locations[0]).resolve().parent)


# 服务调优环境变量命名域：编排机 shell 常导出的服务变量（如 env.sh 的
# OMP_NUM_THREADS=10 / HCCL_BUFFSIZE=1024）不属于 baseline resolved 的起服
# 环境。hyperparam 子进程若原样继承，这些值会被 OptiX trial 带进服务进程，
# 使 trial 环境与 tuner 基线/终测起服脚本不一致，产生伪增益或反向结论。
# 因此按命名域自动剔除，再用 brief 的 baseline env 覆盖回填；网络联通必需
# 变量走白名单保留。新增 VLLM_*/HCCL_*/OMP_* 等无需人工维护名单。
_SERVING_ENV_PREFIXES = ("OMP_", "HCCL_", "PYTORCH_", "VLLM_", "MKL_", "OPENBLAS_")
_SERVING_ENV_EXACT = frozenset({"TASK_QUEUE_ENABLE"})
_SERVING_ENV_KEEP = frozenset({
    "HCCL_SOCKET_IFNAME",
    "HCCL_IF_IP",
    "HCCL_IF_BASE_PORT",
    "GLOO_SOCKET_IFNAME",
    "TP_SOCKET_IFNAME",
    "HCCL_CONNECT_TIMEOUT",
    "HCCL_HOST_SOCKET_PORT_RANGE",
    "HCCL_NPU_SOCKET_PORT_RANGE",
})


def _is_serving_env(name: str) -> bool:
    if name in _SERVING_ENV_KEEP:
        return False
    return name in _SERVING_ENV_EXACT or name.startswith(_SERVING_ENV_PREFIXES)


def spawn_env_table(
    *,
    self_stop_s: int | None,
    reap_mark: str,
    component: str,
    cards: Sequence[int] | None = None,
    base: dict[str, str] | None = None,
    drop_env: Sequence[str] = (),
    drop_serving_env: bool = False,
    serving_env_overlay: dict[str, Any] | None = None,
) -> dict[str, str]:
    """装配 spawn 的完整环境表。

    入：``self_stop_s`` 旧接口兼容参数（忽略，不注入执行时限）、
    ``reap_mark`` 收割标记、``component`` 归因标记、``cards`` 租借卡集
    （解析不出卡面＝None，不钉设备面）、``base`` 底表（缺省继承当前进程环境）、
    ``drop_env`` 要从继承表剔除的键、``drop_serving_env`` 是否按命名域剔除
    继承表里的服务调优变量、``serving_env_overlay`` 剔除后覆盖写入的基线
    serving 环境（通常取自 brief.baseline_reference.launch.env）。
    出：完整环境表。

    **返回完整表而非增量**：``env=`` 是整体替换——只回增量会让 agent 在只剩
    几个变量的空环境里跑，没有 PATH 没有 LD_LIBRARY_PATH。

    设备面双键（脊柱预设设备 env、agent 免自查）：
    ``NPU_VISIBLE_DEVICES``＋``ASCEND_RT_VISIBLE_DEVICES``＝grant 卡集。

    **父子同码面**：agent 子进程按 ``{python} -m msagent...`` 调起，而父进程
    若是从源码树起（``run.py`` 把 ``<repo>/src`` 塞进 ``sys.path``），那次
    插入不会传给子进程——子进程按 site-packages 解析 ``msagent``，于是一个
    run 跑两个码面（父＝树、子＝安装快照），且 ``code-id`` 只报父那一份、
    查不出来。故这里按**父进程 msagent 包的真实位置**钉 ``PYTHONPATH``
    （已有值保序追加在后）：父子从此恒同面，装机形态（editable／快照／
    直接跑树）都不改变这条不变式。
    """
    table = dict(os.environ if base is None else base)
    table.pop(ENV_SELF_STOP_S, None)
    table.pop("TUNER_OPTIX_DEADLINE_EPOCH", None)
    for key in drop_env:
        table.pop(key, None)
    if drop_serving_env:
        for key in [key for key in table if _is_serving_env(key)]:
            del table[key]
        for key, value in (serving_env_overlay or {}).items():
            if isinstance(key, str) and isinstance(value, str):
                table[key] = value
    if cards:
        pin = ",".join(str(c) for c in cards)
        table["NPU_VISIBLE_DEVICES"] = pin
        table["ASCEND_RT_VISIBLE_DEVICES"] = pin
    table[ENV_REAP_MARK] = reap_mark
    table[ENV_COMPONENT] = component
    import_root = _tuner_import_root()
    if import_root:
        existing = table.get("PYTHONPATH") or ""
        parts = [p for p in existing.split(os.pathsep) if p]
        if import_root not in parts:
            parts.insert(0, import_root)
        table["PYTHONPATH"] = os.pathsep.join(parts)
    # SDK 弹头（agent_sdk→CC 运行时）与老弧 runner 共用同一份 claude CLI：
    # 机器用 TUNER_CLAUDE_EXE 钉非缺省路径时同值透传给 CC 运行时的发现面
    # （显式给过 CLAUDE_CODE_EXECUTABLE 的机器不被覆盖）
    pinned_cli = table.get("TUNER_CLAUDE_EXE")
    if pinned_cli:
        table.setdefault("CLAUDE_CODE_EXECUTABLE", pinned_cli)
    return table


def busy_cards_from_smi(
    smi_text: str, cards: Sequence[int], *, threshold_mb: int = FREE_CARD_THRESHOLD_MB
) -> dict[int, bool | None]:
    """按 ``npu-smi info`` 表格判一组卡的忙闲。

    入：``smi_text`` 命令输出、``cards`` 待判卡集、``threshold_mb`` 空闲判据。
    出：卡号→忙闲。True＝忙（HBM 占用超阈）；False＝闲；None＝**探不出**
    （卡不在解析结果里、或该卡无 HBM 读数）——探不出不是闲，调用方按
    unverified 处置（警告后继续，GEAK 态度）。

    解析面复用 :func:`..state.health.parse_npu_smi`（列数随 CANN 版本增减、
    只锚定前几列的同一份解析器——npu-smi 解析在这个仓里只此一家）。

    **卡号按 runtime 设备号对表**：多 chip 机（npu-smi 26.1.1 实测，一板两
    chip）的 NPU 板卡号是 0-7 而 runtime 设备号 Phy-ID 是 0-15，而租借卡号
    （``NPU_VISIBLE_DEVICES``／``ASCEND_RT_VISIBLE_DEVICES``）走的是后者——
    按板卡号对表会查到另一批硬件上去（卡 4-7 查成板 4-7＝Phy-ID 8-15）。
    故 ``phy_id`` 在场优先，缺席（单 chip 机两号同值）回落 ``id``。
    """
    devices = parse_npu_smi(smi_text)
    by_id: dict[int, dict[str, Any]] = {}
    for device in devices:
        key = device.get("phy_id")
        if not isinstance(key, int):
            key = device.get("id")
        if isinstance(key, int):
            by_id[int(key)] = device
    verdict: dict[int, bool | None] = {}
    for card in cards:
        device = by_id.get(int(card))
        used = device.get("hbm_used_mb") if device else None
        if not isinstance(used, int):
            verdict[int(card)] = None  # 探不出：不猜
        else:
            verdict[int(card)] = used > threshold_mb
    return verdict


def check_cards_busy(
    deps: ExecutorDeps, cards: Sequence[int]
) -> tuple[dict[int, bool | None], str | None]:
    """跑一次 ``npu-smi info`` 判卡忙闲（spawn 三闸②的执行面）。

    入：``deps``、``cards`` 租借卡集。出：``(判定表, 探测异常说明)``——
    异常说明非空＝整次探测没跑成（npu-smi 缺席/非零退出），判定表全 None。
    """
    if not cards:
        return {}, None
    try:
        returncode, out, err = deps.scripts._executor(  # noqa: SLF001 - 只读探测
            ["npu-smi", "info"], cwd=None, env=None, timeout=_NPU_SMI_TIMEOUT_SEC
        )
    except FileNotFoundError as exc:
        # 探针缺席（如开发机无 NPU 工具链）＝探测没跑成，不是卡忙——
        # 警告后继续（unverified 态），不让 spawn 炸在这里
        return (
            {int(c): None for c in cards},
            f"npu-smi 探针不可用（{exc}）",
        )
    if returncode != 0:
        return (
            {int(c): None for c in cards},
            f"npu-smi 返回 {returncode}：{(err or out or '')[-200:]}",
        )
    return busy_cards_from_smi(out, cards), None


def wait_cards_free(
    deps: ExecutorDeps,
    cards: Sequence[int],
    *,
    timeout_s: float = CARD_HANDOFF_WAIT_S,
    interval_s: float = CARD_HANDOFF_POLL_S,
    clock: Any = time.monotonic,
    sleep: Any = time.sleep,
) -> tuple[dict[int, bool | None], str | None]:
    """有界等待卡面清零，再判忙闲（spawn 三闸②的交接面）。

    入：``deps``、``cards``、等待上限/步长（可注入 clock/sleep 供测试）。
    出：``(最终判定表, 探测异常说明)``。

    为什么等：上一个服务刚 release 时 HBM 回落有几十秒延迟，直接判忙会让
    spawn 在"上一班还没凉"的窗口被拒（真机实锤：kernel 交接
    ``gpus_busy_at_handoff`` 一撞即 blocked，白等一次人工 resume）。
    等待**只推迟拒绝、不放宽判据**：超时后仍忙照旧交给调用方拒绝；探针
    没跑成（判定全 None）不进入等待，保持原 unverified 语义。
    """
    verdict, error = check_cards_busy(deps, cards)
    deadline = clock() + max(0.0, timeout_s)
    while any(value is True for value in verdict.values()) and clock() < deadline:
        sleep(min(interval_s, max(0.0, deadline - clock())))
        verdict, error = check_cards_busy(deps, cards)
    return verdict, error


def _proc_environ(pid: int) -> dict[str, str] | None:
    """读一个进程的环境面（POSIX /proc；读不到返回 None）。"""
    try:
        raw = Path(f"/proc/{pid}/environ").read_bytes()
    except OSError:
        return None
    table: dict[str, str] = {}
    for entry in raw.split(b"\0"):
        if b"=" not in entry:
            continue
        key, _, value = entry.partition(b"=")
        try:
            table[key.decode("utf-8", "replace")] = value.decode("utf-8", "replace")
        except Exception:  # noqa: BLE001 - 单条坏不挡整表
            continue
    return table


def _reap_candidate_pids() -> list[int]:
    """列出 /proc 里除自身外的候选 pid（POSIX；Windows/读不到＝空表）。"""
    if os.name == "nt":
        return []
    try:
        return sorted(
            int(p.name)
            for p in Path("/proc").iterdir()
            if p.name.isdigit() and int(p.name) != os.getpid()
        )
    except OSError:
        return []


def _reap_kill(pid: int) -> bool:
    """收割一刀（SIGKILL）。出：收割成功或早已死（True）；收不动（False）。"""
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        return True  # 已经不在了——遗留面已清
    except OSError:
        return False  # 收割是尽力而为：单个收不动不挡其余


def reap_by_mark(mark: str) -> list[int]:
    """按 REAP 标记收割遗留进程，出：收割到的 pid 列表。

    spawn 打标（:data:`ENV_REAP_MARK`），collect 终态调用——插件 daemonize
    出自己进程组的子孙（「however it detached」）在这里收。直子与同组进程
    已被组信号/树杀盖住，本函数收的是**脱管的**：按 /proc 环境面扫标记。

    收割用 SIGKILL：走到这里的进程已经过了 TERM 宽限（或其先祖已被收队），
    是确认的遗留。Windows 无 /proc——返回空表（树杀盖直系、脱管孙进程
    收不到，照录局限；部署目标是 Linux 容器）。
    """
    if not mark:
        return []
    reaped: list[int] = []
    for pid in _reap_candidate_pids():
        environ = _proc_environ(pid)
        if environ is None or environ.get(ENV_REAP_MARK) != mark:
            continue
        if _reap_kill(pid):
            reaped.append(pid)
    return reaped


def read_stop_marker(workspace: Path, record: dict[str, Any]) -> dict[str, Any] | None:
    """读人工硬停的来源标记；无标记或对不上本次发车的 ``reap_mark``＝None。

    标记由停机收队路径写（:func:`tuner.kernel_stop.stop_domain_attempts`），
    只在自己动手终止主 pid 前落盘。旧尝试的标记靠 ``reap_mark`` 失配
    自然失效——重试换号后上一次的标记不会冒充本次的死因。
    """
    try:
        marker = json.loads(
            (workspace / STOP_MARKER_NAME).read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        return None
    if not isinstance(marker, dict):
        return None
    if marker.get("reap_mark") != record.get("reap_mark"):
        return None
    return marker


def stopped_by_human_source(workspace: Path, record: dict[str, Any]) -> str | None:
    """出：本尝试的人工硬停来源；无/对不上本次发车的 ``attempt_id``＝None。

    kernel 走盘上已写的退出报告（停机收队路径 ``_stop_attempt`` 落盘的那
    份——``stop_source`` 是它写入的，fresh 的 :func:`_kernel_exit` 观察
    不含）；非 kernel 域走 ``stopped-by.json`` 标记（:func:`read_stop_marker`）。
    attempt_id／reap_mark 锚定与标记同一条纪律——重试换号后旧报告不冒充
    本次死因。
    """
    from domain_agents.kernel.lifecycle import REPORT_NAME

    try:
        written = json.loads((workspace / REPORT_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(written, dict):
        return None
    if written.get("attempt_id") != record.get("reap_mark"):
        return None
    source = written.get("stop_source")
    return str(source) if source else None


def read_spawn_record(workspace: Path) -> dict[str, Any] | None:
    """读 spawn.json 记账；缺失/坏 JSON 返回 None（调用方按「无 spawn」处置）。"""
    try:
        data = json.loads(
            (workspace / SPAWN_FILE_NAME).read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _gate_crash_recovery(
    brief: dict[str, Any], result_path: Path, kernel_failure: str | None = None
) -> tuple[str, list[str], Path | None]:
    """闸①的判卷面：盘上卷过验账才算「已交卷」。

    入：``brief`` 本次调起的委任状、``result_path`` 盘上卷。
    出：``(verdict, errors, quarantined_path)``——

    * ``accepted``：过验账（崩恢复的真交卷——收账归 collect）；
    * ``quarantined``：不过（半写卷/垃圾输出/验账拒）——坏卷隔离改名
      ``result.json.rejected-{ts}`` 留证、发新车（重试环解封：插件真重跑）；
      ``quarantined_path``＝改名后的证据件路径（审计面跟指标走得到证据）；
    * ``quarantine_failed``：隔离动作本身失败（改名不成）——证据不能覆盖、
      重跑不能带坏卷，契约拒交机器层/人工处置。
    """
    errors = ["result.json 不是 JSON 对象"]
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        result = None
        errors = ["result.json 读不出/不是合法 JSON（半写卷或垃圾输出）"]
    if result is not None and not isinstance(result, dict):
        errors = [f"result.json 不是 JSON 对象（{type(result).__name__}）"]
        result = None
    if result is not None:
        errors = [
            f"{e.field}: {e.message}"
            for e in verify_domain_result(brief, result)
        ]
    if kernel_failure:
        errors.append(kernel_failure)
    if not errors:
        return "accepted", [], None
    quarantined = result_path.with_name(
        f"{result_path.name}.rejected-{time.time_ns()}"
    )
    try:
        result_path.rename(quarantined)
    except OSError:
        return "quarantine_failed", errors, None
    return "quarantined", errors, quarantined


# ---------------------------------------------------------------- 进程面 seam


def _launch(
    argv: list[str],
    *,
    env: dict[str, str],
    cwd: Path,
    stdout_path: Path,
    stderr_path: Path,
) -> tuple[int, subprocess.Popen | None]:
    """起脱管子进程，出：``(pid, Popen)``。测试面注入的 seam（真面走 Popen）。

    Popen 是**收尸权**：POSIX 上只有生父能 ``wait()`` 掉子进程的退出状态
    （waitpid 的 ECHILD 检查是内核硬规则），不持有它则杀完只能留 Z 等
    PID 1 收尸。调用方（spawn 记账面）负责保存并在终态路径回收；第二元
    为 ``None`` 仅出现在注入 seam，调用方按「无收尸权」降级。

    平台形态与 :func:`..process.spawn_detached` 同款：POSIX
    ``start_new_session=True`` 起新进程组（pid＝pgid，收队按 ``killpg``）；
    Windows ``DETACHED_PROCESS``＋``CREATE_NEW_PROCESS_GROUP``。stdio 落
    工作区文件不落管道（被杀进程握着管道会把 wait 拖住）。
    """
    with stdout_path.open("a", encoding="utf-8") as out, stderr_path.open(
        "a", encoding="utf-8"
    ) as err:
        if os.name == "nt":
            proc = subprocess.Popen(  # noqa: S603 - argv 经注册件＋占位替换 seam
                argv,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                cwd=str(cwd),
                env=env,
                creationflags=(
                    subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
                ),
            )
        else:
            proc = subprocess.Popen(  # noqa: S603 - 同上
                argv,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                cwd=str(cwd),
                env=env,
                start_new_session=True,
            )
        return proc.pid, proc


def _reap_killed(proc: subprocess.Popen | None, *, deadline_s: float = 5.0) -> int | None:
    """收队后的收尸刀：等子进程退出状态并取走，出退出码（等不到为 None）。

    杀（TERM/KILL）与收尸（waitpid）是两个权限：杀对任何活进程有效，
    wait 只认生父——本函数只在调用方持有 :class:`subprocess.Popen`
    （＝它就是生父）时有效。有界轮询 ``poll()``：正常收队里进程收到
    KILL 后亚秒退出，5s 上限只是挂死现场的保险；超时不假报成功，
    退出码记 None（僵尸留给 PID 1，与「无 Popen」同义）。

    Windows ``Popen.poll()`` 走 ``GetExitCodeProcess``（句柄面），POSIX
    走 ``waitpid(pid, WNOHANG)``（生父面）——平台不对称在 Popen 抽象内
    已消化，调用方不需要分支。
    """
    if proc is None:
        return None
    deadline = time.monotonic() + max(0.0, deadline_s)
    while True:
        try:
            code = proc.poll()
        except Exception:  # noqa: BLE001 - 收尸是善后：句柄坏不拦收队主路径
            return None
        if code is not None:
            return code
        if time.monotonic() >= deadline:
            return None
        time.sleep(min(0.05, max(0.01, deadline - time.monotonic())))


def _signal_group(pid: int, sig: int) -> None:
    """给进程组发信号（POSIX）；找不到组＝已死，静默。"""
    try:
        os.killpg(pid, sig)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def _taskkill_tree(pid: int) -> None:
    """Windows 树杀（无组信号——平台不对称如实记录，process.py 同款立场）。"""
    subprocess.run(  # noqa: S603, S607 - 平台收停原语，PID 来自自有记账
        ["taskkill", "/PID", str(pid), "/T", "/F"],
        capture_output=True,
        check=False,
    )


def _terminate_spawned(pid: int) -> None:
    """收队梯第一刀：TERM 进程组（Windows 树杀——该平台没有温和形态）。"""
    if os.name == "nt":
        _taskkill_tree(pid)
    else:
        _signal_group(pid, signal.SIGTERM)


def _final_kill_spawned(pid: int) -> None:
    """收队梯第二刀：KILL 进程组（Windows 树杀幂等）。"""
    if os.name == "nt":
        _taskkill_tree(pid)
    else:
        _signal_group(pid, signal.SIGKILL)


# 直属子进程收尸登记（进程内、非持久）：pid → Popen。**只补自己亲生的**
# ——daemonize 孙进程与跨进程遗孤不在此列（wait 权只认生父，那些归
# PID 1/容器 init）。条目随进程生命周期蒸发：驱动死了登记一起没了，
# 收尸权自动移交 PID 1，与「从来没登记过」同义，不存在跨 run 复用。
_CHILD_PROCS: dict[int, subprocess.Popen | None] = {}


def _reap_direct_child(pid: int, *, deadline_s: float = 5.0) -> int | None:
    """对一个**本进程亲生的**子进程执行收尸（wait 取走退出状态）。

    入：``pid`` 子进程号（登记表里查 Popen）。出：退出码；查不到句柄
    （恢复后接管的孩子、或登记失败）或等不到退出为 ``None``——退出码
    未知 ≠ 清理失败，调用方按「收尸权不在手」记录即可，不重试不报错。
    """
    proc = _CHILD_PROCS.get(pid)
    if proc is None:
        return None
    code = _reap_killed(proc, deadline_s=deadline_s)
    if code is not None:
        _CHILD_PROCS.pop(pid, None)
    return code


# ---------------------------------------------------------------- spawn


def _is_kernel_entry(slot, argv):
    return slot == pm.KERNEL_SLOT_KEY and isinstance(argv, (tuple, list)) and any(
        flag == "-m" and module == "domain_agents.kernel.kernel_agent_entry"
        for flag, module in zip(argv, argv[1:])
    )


def _probe_optix_handoff_with_wait(manager, plan, *, timeout_s=75.0, interval_s=5.0):
    """Allow recently stopped baseline sockets to drain without authorizing busy ports."""
    deadline = time.monotonic() + timeout_s
    while True:
        report = manager.probe(plan)
        nodes = {n["id"]: n for n in report["deployment"]["nodes"]}
        unavailable = any(
            probe.get("ports", {}).get(str(port)) is not True
            for key, probe in report["nodes"].items()
            for port in nodes[key]["ports"]
        )
        remaining = deadline - time.monotonic()
        if not unavailable or remaining <= 0:
            return report
        time.sleep(min(interval_s, remaining))


def spawn(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """发车闸（工作区互斥）：同一工作区并发发车互斥＋判活守卫，全槽位生效。

    121 刀 2d：互斥此前只给 kernel 入口（``_is_kernel_entry`` 分流），
    hyperparam/optix 走裸 :func:`_spawn`——双驱动下同一工作区的两个发车
    交错覆写 spawn.json（提交窗口重叠），collect 据此收账必然错位。锁按
    slot＋轮键控（kernel 沿用 ``.kernel-spawn.lock`` 语义不变；域槽用
    工作区自己的 ``.domain-spawn.lock``），判活守卫同步推广：重复发车
    不得抹掉活 child 的 pid／REAP 标记（kernel 维持 exit-protocol 条件，
    域槽只认活 pid——无协议标记可依）。双驱动即便绕过上层守卫并发到场，
    后到者也在锁上被拒（KernelBusy＝failed 留痕）。
    """
    params = context.task.params
    brief = params.get("brief")
    slot = params.get("slot") or (brief.get("domain") if isinstance(brief, dict) else None)
    if not slot:
        # 无槽位＝装配面坏任务——直走 _spawn 吃它的契约拒，不替它造
        # domains/<None>/ 的伪工作区
        return _spawn(context, deps)
    is_kernel = slot == pm.KERNEL_SLOT_KEY

    from domain_agents.kernel.lifecycle import KernelBusy, exclusive_lock

    workspace = (
        kernel_round_dir(Path(deps.run_dir), int(params.get("macro_cycle", 0)),
                         int(params.get("round_no", 0)))
        if is_kernel
        else domain_round_dir(Path(deps.run_dir), str(slot),
                              int(params.get("macro_cycle", 0)),
                              int(params.get("round_no", 0)))
    )
    # token 停牌拒发闸:预算已耗尽时不再发新车——停牌死的豁免(不占发车
    # 预算)是为「改预算后续跑不被故障护栏挡」,反向不能把「预算没了仍
    # 无限重试」也放行(停牌-重发-再停牌死循环)。拒发后相位层走 token 门
    # 停泊(BLOCKED)。fail-open:判定吃 meter 账面,失明/无预算不拦。
    from tuner import token_stop

    try:
        if token_stop.should_stop(deps.run_dir):
            return failed(
                "token 预算已耗尽——拒发新车(改预算 resume --token-budget 续跑,"
                "停牌豁免不等于无限重试)",
                ERROR_ENVIRONMENT,
                metrics={"token_budget_exhausted": True},
            )
    except Exception:  # noqa: BLE001 —— 拒发面自身故障不拦发车主路径
        pass
    try:
        with exclusive_lock(workspace / (".kernel-spawn.lock" if is_kernel else ".domain-spawn.lock")):
            previous = read_spawn_record(workspace) or {}
            pid = previous.get("pid")
            guarded = previous.get("kernel_exit_protocol") == 1 if is_kernel else True
            if guarded and isinstance(pid, int) and _pid_alive(pid):
                # Before the first result exists a duplicate spawn could already
                # erase the live child's PID and its unique REAP mark.
                return succeeded(metrics={"still_running": True, "pid": pid})
            return _spawn(context, deps)
    except KernelBusy as exc:
        return failed(str(exc), ERROR_SCRIPT)


def _spawn(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """发车一个域轮插件进程（``domain.spawn``）。

    入：``context.task.params`` 需含 ``slot``／``macro_cycle``／``round_no``／
    ``brief``（生成器产物 dict）／``invocation``（注册件 argv 模板）／
    ``form``／``lease_window_s``（**``None``＝不设租约上限**，缺省态）；
    支持 ``grant_cards``（租借型卡集）、
    ``min_run_window_s``（域类型最小可跑窗，缺省用注册件模块常量）、
    ``entry``（插件标识，记账审计面）。
    出：成功时产物为 ``domains/<slot>/cM-rN/handoff_brief.json`` 与
    ``spawn.json``（记账），metrics 带 pid／收割标记／租约（租约可为 None）。

    已有 result.json 时优先收账；卡忙时不发车。显式业务预算在交接前复核，
    旧租约字段不参与执行准入。**§3.2 让渡序列**（停自家 serve→排干验零→世界态）
    是机器层在派发本任务**之前**编排好的前置链——走到这里时卡面按机器层
    的序列已经让渡完毕，本执行器的②闸是兜底复核（§3.2-2 的两个「占用
    清零检查」一头在机器层、一头在此）。
    """
    params: dict[str, Any] = context.task.params
    brief = params.get("brief")
    # 生成面 fail-closed 的具名出口（11-25）：brief 装配抛 ValueError 时规划器
    # 只塞了 ``{"assembly_error": …}``，此前一律落成"缺少 brief"的笼统失败——
    # 量化底座接入后新增了两条装配期拒绝（argv 找不到模型 token / 多节点部署），
    # 真因必须当场点名，不能让人对着"缺少 brief"猜。
    if isinstance(brief, dict) and brief.get("assembly_error"):
        reason = str(brief.get("assembly_error"))
        return failed(
            f"任务书装配失败（生成面 fail-closed，未发车）：{reason}"
            "——按生成面单源补齐 resolved／底座记账后重跑（resume 重派）",
            ERROR_CONTRACT,
            metrics={"assembly_error": reason},
        )
    if not isinstance(brief, dict):
        return failed(
            "缺少 brief（生成器产物）——spawn 只发车装配好的委任状，"
            "不接受半成品；核对生成面（build_domain_brief）补齐后重提",
            ERROR_CONTRACT,
        )
    brief = json.loads(json.dumps(brief))
    from tuner.budget import control
    budget = control(deps.run_dir, str(brief.get("domain") or ""))
    if budget is not None:
        brief["process"]["budget_control"] = budget
    errors = validate_domain_brief(brief, path="handoff_brief.json")
    if errors:
        return failed(
            "brief 不过词表门（生成面 bug——校验器会拒的件就不该派到 spawn；"
            "核对生成面的单源输入后重提）："
            + "；".join(f"{e.field}: {e.message}" for e in errors[:6]),
            ERROR_CONTRACT,
            metrics={"validation_errors": [f"{e.field}: {e.message}" for e in errors]},
        )

    slot = str(params.get("slot") or brief.get("domain") or "")
    macro_cycle = int(params.get("macro_cycle", 0))
    round_no = int(params.get("round_no", 0))
    invocation = params.get("invocation")
    if not isinstance(invocation, (list, tuple)) or not invocation:
        return failed(
            "缺少 invocation（注册件 argv 模板）——没有调起命令；"
            "核对域注册件后重派",
            ERROR_CONTRACT,
        )
    raw_lease = params.get("lease_window_s")
    if raw_lease is None:
        # 不设租约上限（现行缺省）：不产 deadline_epoch、不注入自停预算，
        # collect 不按租约到期收队。显式整数才恢复旧「租约帽」行为。
        lease_window_s: int | None = None
    elif (
        isinstance(raw_lease, bool)
        or not isinstance(raw_lease, int)
        or raw_lease < 0
    ):
        return failed(
            "lease_window_s 非法（应为非负整数秒，或 null＝不设上限）——"
            "机器层租约参数写坏了；核对后重派",
            ERROR_CONTRACT,
        )
    else:
        lease_window_s = None  # Legacy field is accepted, but cannot impose an execution deadline.

    grant_cards = params.get("grant_cards") or []
    grant_cards = [int(c) for c in grant_cards]
    # 租借凭证（分型退役后恒为租借型）：发车必须带卡——设备 env 无从钉
    # ＝租借边界的机器面落空
    if not grant_cards:
        return failed(
            "spawn 缺 grant_cards——设备面 env（开放点七）无从钉，"
            "租借边界的机器面落空；核对 §3.2 让渡序列带上卡集后重派",
            ERROR_CONTRACT,
        )

    process = brief.get("process") or {}
    workspace_str = str(process.get("workspace_dir") or "")
    result_str = str(process.get("result_path") or "")
    if not workspace_str or not result_str:
        return failed(
            "brief.process 缺 workspace_dir/result_path——工作区布局是发车前提；"
            "核对生成面 process 段后重派",
            ERROR_CONTRACT,
        )
    workspace = Path(workspace_str)
    result_path = Path(result_str)
    if process.get("round_budget"):
        from tuner.round_budget import grant, invocation_briefs, invocation_identity
        try:
            if process["round_budget"] != grant(deps.run_dir, slot):
                raise ValueError("brief allocation differs from frozen plan")
            # 按调用身份比较（brief_id/domain/macro_cycle/round/workspace_dir），
            # 不比较整份 brief：process.time_budget 等随装配时刻变化的运行期账
            # 会让「同一委托的崩溃重试」被误判成另一份调用（11-24 缺陷报告：
            # quant 崩溃重试即熔断）。
            saved = {invocation_identity(item)
                     for item in invocation_briefs(deps.run_dir, slot)}
            if saved and invocation_identity(brief) not in saved:
                allocation_id = (process.get("round_budget") or {}).get(
                    "allocation_id", "<unknown>"
                )
                raise ValueError(
                    f"allocation {allocation_id} already belongs to a different "
                    "frozen invocation（同一配额只对应一次调用：重试须沿用原轮次"
                    "与原工作区，不得改指）"
                )
        except (ValueError, OSError, KeyError) as exc:
            return failed(
                f"轮次配额核对失败：{exc}——核对冻结配额的调用身份后重提",
                ERROR_CONTRACT,
            )
    workspace.mkdir(parents=True, exist_ok=True)
    brief_path = workspace / BRIEF_FILE_NAME
    supervised = _is_kernel_entry(slot, invocation)
    previous = (read_spawn_record(workspace) or {}) if supervised else {}
    prior_exit = None
    retry = previous.get("kernel_exit_protocol") == 1 and int(params.get("spawn_attempt") or 1) > 1
    if retry:
        from domain_agents.kernel.contracts import read_json

        # A retry belongs to the original handoff. In particular, never rewrite
        # the frozen input if a caller supplies a different resource grant or plan.
        try:
            if (read_json(brief_path) != brief or previous.get("brief_path") != str(brief_path)
                    or previous.get("result_path") != str(result_path) or not previous.get("reap_mark")
                    or type(previous.get("pid")) is not int or previous["pid"] <= 0):
                raise ValueError("previous spawn record or frozen brief differs")
            prior_exit = _kernel_exit(previous, brief_path, deps)
        except (OSError, ValueError, KeyError) as exc:
            return failed(
                f"算子重试无法核对原委任状（{exc}）。请使用原 run 的 brief 和进程记录重提",
                ERROR_CONTRACT,
                metrics={"human_required": "重试与原委任状/进程记录对不上——机器不许改冻结面"},
            )

    # ── 三闸①：崩溃恢复优先（§3.1-2）——盘上已有回账件不盲目重跑。
    # 卷要在场**且过验账**才算「已交卷」：半写的卷（被杀在 flush 中途）或
    # 验账不过的卷若被 already_finished 短路，会卡死重试环（retry spawn→
    # 闸①见卷→collect 验账拒→retry……插件从未真重跑）——坏卷隔离改名
    # 留证、发新车；隔离动作本身失败才契约拒（证据不能覆盖、重跑不能带坏卷）
    quarantine_metrics: dict[str, Any] | None = None
    install_evidence = Path(deps.run_dir) / brief["process"].get("evidence_dir", str(workspace / "evidence"))
    if (supervised and (prior_exit or {}).get("state") != "succeeded"
            and (install_evidence / "workflow/runtime-install.json").is_file()):
        from domain_agents.kernel.context import KernelContext
        from domain_agents.kernel.lifecycle import exclusive_lock
        from domain_agents.kernel.runtime_install import recover_install
        try:
            kernel_context = KernelContext.load(brief_path, Path(deps.run_dir))
            with exclusive_lock(workspace / ".kernel-attempt.lock"):
                recovered = recover_install(kernel_context, attempt_id=previous.get("reap_mark"))
            if recovered is not None:
                return succeeded(metrics={"already_finished": True, "result_path": str(result_path),
                                           "gate": "runtime_install_recovery"})
        except (ValueError, OSError, KeyError) as exc:
            return failed(f"Kernel 安装恢复失败：{exc}", ERROR_CONTRACT,
                          metrics={"human_required": "kernel_install_recovery_pending"})
    if result_path.is_file():
        kernel_failure = None
        if previous.get("kernel_exit_protocol") == 1:
            exit_report = prior_exit or _kernel_exit(previous, brief_path, deps)
            if exit_report["state"] == "failed":
                kernel_failure = exit_report["message"]
        verdict, gate_errors, quarantined_path = _gate_crash_recovery(
            brief, result_path, kernel_failure
        )
        if verdict == "accepted":
            return succeeded(
                metrics={
                    "already_finished": True,
                    "result_path": str(result_path),
                    "gate": "crash_recovery",
                }
            )
        if verdict == "quarantine_failed":
            return failed(
                f"盘上 result.json 验账不过且隔离失败（{result_path}）——"
                "证据不能覆盖、重跑不能带坏卷；人工处置该件后重派",
                ERROR_SCRIPT,
                metrics={
                    "quarantine_failed": True,
                    "result_path": str(result_path),
                    "quarantine_reasons": gate_errors[:6],
                },
            )
        quarantine_metrics = {
            # 记改名后的证据件路径（原路径 rename 后已不存在——审计面
            # 跟指标走要能走到证据）
            "quarantined_result": str(quarantined_path or result_path),
            "quarantine_reasons": gate_errors[:6],
        }

    retry_state = {}
    resume_kernel = False
    reopened_receipt = None
    if retry and prior_exit["state"] == "failed":
        if cleanup := _cleanup_model_services(brief, deps.run_dir):
            return cleanup
        from domain_agents.kernel.contracts import atomic_json

        # Preserve the previous error before the entry publishes a new running
        # report. Clean orphaned descendants by the previous unique token only.
        history = workspace / f"kernel-exit-attempt-{int(params['spawn_attempt']) - 1}.json"
        atomic_json(history, prior_exit)
        retry_state = {"previous_attempt_id": previous["reap_mark"],
                       "previous_kernel_exit": str(history),
                       "retry_reaped_pids": reap_by_mark(previous["reap_mark"])}
        # If the child never reached its entrypoint there is no state to restore.
        # A matching running/failed boot record is handled by the CLI itself.
        # 续跑依据：states/ 状态链（含尚未 committed 的 setup draft）在场即可接。
        from domain_agents.kernel.state_machine.engine import state_chain_exists

        resume_kernel = state_chain_exists(workspace)
        if not resume_kernel:
            from domain_agents.kernel.lifecycle import REPORT_NAME
            try:
                saved = read_json(workspace / REPORT_NAME)
                resume_kernel = (saved.get("pid") == previous["pid"]
                                 and saved.get("attempt_id") == previous["reap_mark"])
            except ValueError:
                pass
    elif retry and not result_path.exists():
        # The established needs_input recovery protocol moves the old result
        # after supplying input. Keep its receipt and permit this handoff only.
        from domain_agents.kernel.context import KernelContext

        session = KernelContext.load(brief_path, Path(deps.run_dir))
        receipt = session.writable(session.evidence / "invocation_receipt.json")
        archived = workspace / f"kernel-receipt-attempt-{int(params['spawn_attempt']) - 1}.json"
        try:
            previous_receipt = read_json(receipt if receipt.exists() else archived)
        except ValueError:
            previous_receipt = {}
        if (previous_receipt.get("attempt_id") != previous["reap_mark"]
                or previous_receipt.get("domain_status") != "needs_input"):
            return failed(
                "算子已完成，但工作区缺少已验收的结果。请核对并恢复原算子结果后重新收账",
                ERROR_CONTRACT,
                metrics={"human_required": "已交卷的终态结果不在场——盘上证据要人核对恢复"},
            )
        if receipt.exists():
            reopened_receipt = (receipt, archived)
        retry_state = {"previous_attempt_id": previous["reap_mark"], "previous_kernel_receipt": str(archived)}
        resume_kernel = True

    # ── 三闸②：卡忙检查（租借型；探不出＝警告后继续，GEAK 态度）
    busy_note = ""
    recipe = (brief.get("baseline_reference") or {}).get("launch", {}).get("recipe_ref")
    deployment = None
    if recipe:
        try:
            deployment = json.loads(Path(recipe).read_text(encoding="utf-8")).get("deployment")
        except (OSError, ValueError):
            pass
    if deployment is not None:
        from domain_agents.common.model_service import DeploymentManager
        try:
            if slot == "hyperparam" and deployment.get("mechanism") == "pd_disaggregated":
                import copy
                probe_plan = copy.deepcopy(deployment)
                for node in probe_plan["nodes"]:
                    node["ports"] = sorted(set(node["ports"]) | set(brief["resource_grant"]["service_ports"][node["host"]]))
            else:
                probe_plan = deployment
            manager = DeploymentManager(workspace / "evidence/model-service-handoff")
            if slot == "hyperparam" and deployment.get("mechanism") == "pd_disaggregated":
                target_probe = _probe_optix_handoff_with_wait(manager, probe_plan)
            else:
                target_probe = manager.probe(probe_plan)
            by_id = {n["id"]: n for n in target_probe["deployment"]["nodes"]}
            for key, probe in target_probe["nodes"].items():
                node = by_id[key]
                if slot == "hyperparam" and deployment.get("mechanism") == "pd_disaggregated":
                    unavailable = [port for port in node["ports"] if probe.get("ports", {}).get(str(port)) is not True]
                    if unavailable:
                        return failed(f"目标 {key} 的 OptiX 授权端口不可用：{unavailable}", ERROR_ENVIRONMENT)
                verdict = busy_cards_from_smi(probe["npu_smi"], node["runtime_device_ids"])
                if any(value is True for value in verdict.values()):
                    # metrics 与 elif grant_cards 分支同款（121 刀 3）：
                    # _spawn_outcome_of 只认 metrics——不带则 busy 形态落进
                    # 普通失败重派、3×3s 连撞 L4 熔断，机器层设计好的
                    # SPAWN_BUSY_REFUSED→BLOCKED（可解除）从不触发
                    return failed(
                        f"目标 {key} 的授予卡仍忙：{verdict}",
                        "gpus_busy_at_handoff",
                        metrics={
                            "gpus_busy_at_handoff": [
                                card for card, is_busy in verdict.items() if is_busy
                            ],
                            "hbm_verdict": {str(k): v for k, v in verdict.items()},
                            "target": str(key),
                        },
                    )
        except (OSError, ValueError) as exc:
            return failed(f"多目标让渡复核失败：{exc}", ERROR_ENVIRONMENT)
    elif grant_cards:
        verdict, probe_error = wait_cards_free(deps, grant_cards)
        if probe_error is not None:
            busy_note = f"卡忙探针没跑成（{probe_error}）——unverified，警告后继续"
        busy = [card for card, is_busy in verdict.items() if is_busy]
        if busy:
            return failed(
                f"租借卡忙（{busy}，HBM 占用超 {FREE_CARD_THRESHOLD_MB}MB）"
                "——gpus_busy_at_handoff：卡面未清零不交割，域轮跳过"
                "（§3.2 让渡序列的机器面没走完或外部占用）",
                "gpus_busy_at_handoff",
                metrics={
                    "gpus_busy_at_handoff": busy,
                    "hbm_verdict": {str(k): v for k, v in verdict.items()},
                },
            )
        unverified = [c for c, v in verdict.items() if v is None]
        if unverified and not busy_note:
            busy_note = f"卡 {unverified} 探不出忙闲（unverified）——警告后继续"

    # ── brief 落盘（单点写盘：生成器纯装配、本执行器交付）
    if budget is not None:
        budget = control(deps.run_dir, slot, start=True)
        brief["process"]["budget_control"] = budget
    if not retry:
        brief_path.write_text(
            json.dumps(brief, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    for sub in ("scratch", "evidence"):
        (workspace / sub).mkdir(parents=True, exist_ok=True)

    try:
        argv = resolve_invocation(
            invocation,
            brief_path,
            run_root=Path(deps.run_dir),
            python_executable=sys.executable,
        )
    except ValueError as exc:
        return failed(str(exc) + "——核对注册件 invocation", ERROR_CONTRACT)
    if resume_kernel and "--resume" not in argv:
        argv.append("--resume")

    from tuner.domains.registry import builtin_registry
    from tuner.executors.post_run_verifier import snapshot

    reap_mark = uuid.uuid4().hex
    entry = builtin_registry().entry_for(slot)
    try:
        verification = snapshot(entry) if entry is not None else None
    except (OSError, ValueError, TypeError) as exc:
        return failed(f"无法读取后置验证开关：{exc}。请核对注册角色和 agent-sdk.yaml 后重试", ERROR_CONTRACT)
    component = f"domain:{slot}:c{macro_cycle}-r{round_no}"
    self_stop_s = None
    hyperparam = slot == "hyperparam"
    baseline_env = (
        ((brief.get("baseline_reference") or {}).get("launch") or {}).get("env")
        if hyperparam else None
    )
    env = spawn_env_table(
        self_stop_s=self_stop_s,
        reap_mark=reap_mark,
        component=component,
        cards=None if deployment is not None else grant_cards or None,
        drop_serving_env=hyperparam,
        serving_env_overlay=baseline_env if isinstance(baseline_env, dict) else None,
    )

    started_epoch = time.time()
    # 租约 None＝不设上限：不产 deadline_epoch（记账键保留、值为 null）
    deadline_epoch = None
    # A transient gateway error from an older attempt must not determine the
    # next attempt's failure class. spawn.json points collect to the current logs.
    stdout_path = workspace / (f"spawn.{reap_mark}.stdout.log" if retry else STDOUT_LOG_NAME)
    stderr_path = workspace / (f"spawn.{reap_mark}.stderr.log" if retry else STDERR_LOG_NAME)
    try:
        if reopened_receipt:
            reopened_receipt[0].replace(reopened_receipt[1])
        pid, proc = _launch(
            argv,
            env=env,
            cwd=workspace,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
        )
    except OSError as exc:
        return failed(
            f"插件进程起不来（{type(exc).__name__}: {exc}）——argv 首项 "
            f"{argv[0]!r}（核对注册件 invocation 的可执行面）",
            ERROR_SCRIPT,
        )
    # 收尸权登记：进程内持有 Popen，本进程 kill 的孩子由本进程 wait 掉
    # （POSIX wait 只认生父；跨进程收尸被内核 ECHILD 拒）。dict 键＝pid，
    # 进程退出/崩溃随内存蒸发——那时收尸权一并移交 PID 1，与现状同义。
    _CHILD_PROCS[pid] = proc

    record = {
        "pid": pid,
        "argv": argv,
        "slot": slot,
        "entry": str(params.get("entry") or ""),
        "reap_mark": reap_mark,
        "component": component,
        "spawn_attempt": int(params.get("spawn_attempt") or 1),
        "started_epoch": started_epoch,
        "post_run_verification": verification,
        "deadline_epoch": deadline_epoch,
        "budget_observation_only": True,
        "lease_window_s": lease_window_s,
        "self_stop_s": self_stop_s if self_stop_s is not None and self_stop_s > 0 else None,
        "brief_path": str(brief_path),
        "result_path": str(result_path),
        "stdout_log": str(stdout_path),
        "stderr_log": str(stderr_path),
        **retry_state,
    }
    if supervised:
        from domain_agents.kernel.contracts import atomic_json
        record["kernel_exit_protocol"] = 1
        atomic_json(workspace / SPAWN_FILE_NAME, record)
    else:
        (workspace / SPAWN_FILE_NAME).write_text(
            json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    rel_brief = _rel(deps, brief_path)
    rel_spawn = _rel(deps, workspace / SPAWN_FILE_NAME)
    metrics: dict[str, Any] = {
        "pid": pid,
        "reap_mark": reap_mark,
        "lease_window_s": lease_window_s,
        "deadline_epoch": deadline_epoch,
        "self_stop_s": record["self_stop_s"],
        "component": component,
        "spawn_attempt": record["spawn_attempt"],
    }
    if resume_kernel:
        # 续跑事实进回执：协调器据它落 kernel_attempt_resumed 事件——盯守面
        # 此前只看到「又派了一轮 spawn」，分不出重发与续跑
        metrics["kernel_resumed"] = True
        metrics["resumed_from_round"] = _published_round(workspace)
    if busy_note:
        metrics["busy_probe_note"] = busy_note
    if quarantine_metrics:
        metrics.update(quarantine_metrics)
    _log_runtime(
        deps.run_dir,
        slot,
        phase="running",
        workspace=_rel(deps, workspace),
        result_name=result_path.name,
        attempt=record["spawn_attempt"],
        detail=f"已发车（pid={pid}）",
    )
    return succeeded(
        artifacts=[artifact(rel_brief, "domain_brief"), artifact(rel_spawn, "domain_spawn")],
        metrics=metrics,
    )


def _log_runtime(run_dir: Path, slot: str, *, phase: str, **fields: Any) -> None:
    """把本域轮的粗粒度状态 upsert 进 run 根的 agent 运行态账。

    入：``run_dir`` run 根、``slot`` 域槽位名、``phase`` 粗粒度状态
    （running/delivered/failed）、其余字段透传
    :func:`tuner.state.agent_runtime.record_slot`。出：无。

    用户实时查看面（``agent_runtime.md``）：每 slot 恒一条最新状态——
    发车置 running、交卷置 delivered（带申报收益）、异常退出置 failed
    （带错误类与日志尾）。fail-soft：账是善后，记录面异常吞掉不拦结论。
    """
    try:
        record_slot(
            run_dir,
            slot,
            phase=phase,
            **fields,
        )
    except Exception:  # noqa: BLE001 — fail-soft 与 record_slot 内部同纪律
        return


def _rel(deps: ExecutorDeps, path: Path) -> str:
    """产物声明用 run 目录相对路径；越界（绝对挂载形态）退绝对路径。"""
    try:
        return path.relative_to(deps.run_dir).as_posix()
    except ValueError:
        return str(path)


def _stop_domain_services(brief, run_dir) -> dict | None:
    """停本工作区自建部署的远端服务（kernel/hyperparam 面），回执制、不裁决。

    出：该域不起远端服务（非 kernel/hyperparam）为 None；停毕
    ``{"stopped": True}``；失败 ``{"stopped": False, "error": ...}``。
    裁决权在调用方：交卷/无卷退出路径（:func:`_cleanup_model_services`）
    失败即 failed；kernel supervised 失败出口（121 刀 1a）失败**只附回执
    进 metrics**——清理失败不许吞掉 kernel 失败本体（那个失败才是判定
    面要消费的事实），fail-soft 纪律与 collect 其余路径一致。
    """
    if brief.get("domain") not in {"kernel", "hyperparam"}:
        return None
    from domain_agents.common.model_service.manager import cleanup_workspace
    try:
        workspace = Path(brief["process"]["workspace_dir"])
        workspace = workspace if workspace.is_absolute() else Path(run_dir) / workspace
        cleanup_workspace(workspace, run_dir)
        if brief.get("domain") == "hyperparam":
            from domain_agents.optix.cleanup import check_legacy_cleanup

            check_legacy_cleanup(workspace)
    except Exception as exc:  # noqa: BLE001 — 收账外设：清理失败降级为回执，不击穿收账
        # 真机实锤（gpt-oss run）：域末 collect 在"服务还活着"的释放路径上
        # 抛出非 (OSError, ValueError) 异常（AttributeError），异常穿透到
        # dispatcher，整轮 collect 判 crash、合法 result.json 随之丢失。
        # 清理是善后：失败要留下回执让调用方决定，而不是炸掉收账主路径。
        return {"stopped": False, "error": f"{type(exc).__name__}: {exc}"}
    return {"stopped": True}


def _cleanup_model_services(brief, run_dir):
    receipt = _stop_domain_services(brief, run_dir)
    if receipt is not None and not receipt.get("stopped"):
        return failed(
            f"{brief['domain']} 服务未确认释放：{receipt.get('error')}",
            ERROR_ENVIRONMENT,
            metrics={"human_required": "kernel_service_cleanup_pending"} if brief["domain"] == "kernel" else {},
        )
    return None


# ---------------------------------------------------------------- collect

# 共享网关自愈窗口期间常见的瞬时信号（401/429/503 形）——curated 小表，不是
# "任何带数字的报错都算瞬时"：故意窄，宁可漏判（落 ERROR_SCRIPT 走正常的
# 快速失败路径，不耽误真错误该拦就拦）也不错判（把真错误误判成瞬时、
# 白白拖慢熔断——B24 真机实锤：共享网关某席位触发限额自动切换，~5 分钟
# 自愈窗口期间连撞 401 Invalid token，固定 3 次/约 3 分钟的熔断比网关自愈
# 还快，在它恢复完之前就先拦停了）
_GATEWAY_TRANSIENT_SIGNATURES = (
    "401",
    "429",
    "503",
    "invalid token",
    "rate limit",
    "rate_limit",
    "overloaded",
    "service unavailable",
    "temporarily unavailable",
)


def _classify_exit_without_result(stderr_tail: str) -> str:
    """入：``spawn.stderr.log`` 的尾段。出：命中已知瞬时网关信号即
    :data:`ERROR_GATEWAY_TRANSIENT`（退避节奏见
    ``phases/handlers.py::PlanContext.gateway_backoff_remaining_s``），
    其余原样 :data:`ERROR_SCRIPT`（不猜，走既有的快速失败路径）。
    """
    lowered = stderr_tail.lower()
    if any(signature in lowered for signature in _GATEWAY_TRANSIENT_SIGNATURES):
        return ERROR_GATEWAY_TRANSIENT
    return ERROR_SCRIPT


def _published_round(workspace: Path) -> int | None:
    """出：kernel 自己发布到第几轮（states/ 状态链的最大 committed 轮号）；
    无链／读不出／尚未过基线＝None。

    只读这一个数：完整哈希链校验是 kernel 包的事（``state_machine.engine``），
    编排器这边读它只为「续跑从哪接」与盯守面的进度点名，读不出不挡任何判定。
    """
    from domain_agents.kernel.state_machine.engine import published_round

    return published_round(workspace)


def _kernel_exit(record, brief_path, deps):
    from domain_agents.kernel.lifecycle import observe_exit

    return observe_exit(brief_path, Path(deps.run_dir), pid=record["pid"],
                        attempt_id=record["reap_mark"])


# kernel_exit.json 的 reason → 人话（停泊文案与收账回执同源；表外 reason
# 原样回显，不猜）
_KERNEL_EXIT_REASON_TEXT = {
    "invalid_brief": "冻结委任状读不出或不合法",
    "invalid_state": "恢复前的状态门拒收（检查点坏／工作区属于别的委任状／已交过终态回执）",
    "oom": "内存/显存耗尽",
    "interrupted": "被中断（SIGINT）",
    "signal": "被信号终止",
    "timeout": "SDK 调用超时",
    "cancelled": "SDK 调用被取消",
    "sdk_error": "SDK 调用未完成",
    "exception": "角色进程抛异常",
    "process_exit": "进程非零退出",
    "process_lost": "进程退出且未留终态记录",
}

# 结构性不可自愈的死因 → 停泊判据（人话，进停泊文案）：同一份冻结委任状
# 重试多少次都是同一结果
_KERNEL_UNFIXABLE_REASONS = {
    "invalid_brief": "冻结委任状本身不可用——重试同一份必同死",
    "invalid_state": "恢复前的状态门拒收——重试换不出别的结果，要人裁工作区现状",
}


def _kernel_exit_archive(workspace: Path, spawn_attempt: int) -> dict[str, Any]:
    """出：上一尝试号的归档死因（spawn 重试路径所落）；无/坏＝空字典。"""
    if spawn_attempt <= 1:
        return {}
    path = workspace / f"kernel-exit-attempt-{spawn_attempt - 1}.json"
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return saved if isinstance(saved, dict) else {}


def _same_kernel_death(left: dict[str, Any], right: dict[str, Any]) -> bool:
    keys = ("reason", "message", "exit_code", "signal")
    return bool(left) and all(left.get(k) == right.get(k) for k in keys)


def kernel_human_required(
    report: dict[str, Any],
    *,
    workspace: Path,
    spawn_attempt: int,
    error_class: str,
) -> str:
    """出：这一败需要人介入的判据（人话，供停泊文案点名）；可自动重试＝空串。

    两条判据并联，任一成立即「一败即停」——不再烧满 L4 熔断账（每笔失败
    烧掉一次完整 agent 调起，而这两类重试换不出别的结果）：

    * **结构性不可自愈**：冻结委任状本身不可用、恢复前的状态门拒收（检查点
      坏／工作区属于别的委任状／已交过终态回执）、或检查点读不出——续跑的
      依据已坏，机器自己换不出一条好路。
    * **同死因复现**：本次死因与上一尝试的归档件逐键一致（reason/message/
      exit_code/signal）——续跑已经用一次完整调起证明了换不出路。

    瞬时网关信号（:data:`ERROR_GATEWAY_TRANSIENT`）一律不判人工类：那条有
    自己的退避重试面（``PlanContext.gateway_backoff_remaining_s``），同一
    网关抖动连着两次也该等退避而不是叫人。

    **人工硬停的死亡不判人工类**：退出报告带 ``stop_source``（停机收队
    路径所写——``tuner stop``/信号收口/follow Ctrl+C）时死因是人的动作，
    不是 agent 的失败模式——「同死因复现」对它必然成立（两次 stop 的
    报告逐键一样），拿它叫人等于让人给自己解释自己按的停机键。人工停＋
    续跑是所有者的操作，发车预算与人工类判定都豁免（预算退款见
    :func:`domain_machine._retry_or_fail`）。
    """
    if error_class == ERROR_GATEWAY_TRANSIENT:
        return ""
    if report.get("stop_source"):
        return ""
    unfixable = _KERNEL_UNFIXABLE_REASONS.get(str(report.get("reason") or ""))
    if unfixable:
        return unfixable
    checkpoint_error = report.get("checkpoint_error")
    if checkpoint_error:
        return f"检查点读不出（{checkpoint_error}）——续跑的依据已坏"
    if _same_kernel_death(_kernel_exit_archive(workspace, spawn_attempt), report):
        return "续跑后死因与上一尝试逐键一致——换不出路"
    return ""


def kernel_failure_text(
    report: dict[str, Any],
    *,
    workspace: Path,
    spawn_attempt: int,
    stderr_log: str = "",
) -> str:
    """出：算子 agent 中断的人话块（收账回执与停泊文案的单一来源）。

    必答四问：死在哪一步、已完成到第几轮、人该动什么、续跑会从哪接着跑。
    ``last_completed_round`` 缺席＝连基线都没发布，续跑等于重做同一份委任状
    （spawn 重试面无检查点即不带 ``--resume``）——承诺按真实形态写，不许
    在没有检查点时许诺「从第 N+1 轮继续」。
    """
    reason = str(report.get("reason") or "unknown")
    lines = [
        f"算子优化 agent 第 {spawn_attempt} 次尝试中断："
        f"{_KERNEL_EXIT_REASON_TEXT.get(reason, reason)}（reason={reason}）"
    ]
    done = report.get("last_completed_round")
    if isinstance(done, int) and not isinstance(done, bool) and done >= 0:
        lines.append(f"已完成到第 {done} 轮（该轮代码与证据在检查点里，续跑会整体恢复）")
        promise = f"排除原因后 resume --unblock 会让 agent 从第 {done + 1} 轮继续，不是重头跑"
    else:
        lines.append("本次尝试未发布任何完整轮次（连基线都没过），无可恢复的检查点")
        promise = "排除原因后 resume --unblock 会重调 agent 从零跑同一份委任状"
    message = str(report.get("message") or "").strip()
    if message:
        lines.append(f"死因原文：{message[:400]}")
    if reason == "process_lost" and stderr_log:
        lines.append(f"进程没留终态记录，真实报错看 stderr 尾：{stderr_log}")
    lines.append(f"工作区（证据与现场）：{workspace}")
    lines.append(promise)
    lines.append(
        "但处置若需要改委任状（资源授权/计划/目标），就不能续跑——冻结面拒收"
        "不一致的 brief，只能新调一次 agent（新工作区，本次检查点作废）"
    )
    return "\n".join(lines)


def collect(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """``domain.collect`` 的入口：执行器自身异常时按盘上结果降级收账。

    入：``context``／``deps``，与 :func:`_collect_impl` 同。出：``TaskResult``。

    为什么需要这一层（真机实锤：gpt-oss run 里 kernel/hyperparam 两次域末
    collect 抛 ``AttributeError``，两份合法 result.json 都没被读入、轮次被
    判 ``round_failed``，+27.59%/+7.76% 的收益烟消云散）：

    * collect 是"开箱工具"——域把结果写盘、进程退出，collect 才去读；
      工具自己在开箱路上崩了，不等于"货不合格"；
    * 只要 result.json 可解析且过 ``verify_domain_result``，就按 result 的
      status 收账，metrics 标 ``degraded_collect``（带异常摘要）供审计；
    * 验不过/读不出/result 不在场，仍按原路径抛给 dispatcher 判 failed——
      降级只救"工具坏"，不赦免"货坏"。
    """
    try:
        return _collect_impl(context, deps)
    except Exception as exc:  # noqa: BLE001 — 降级面见函数 docstring
        # 降级会吞掉异常（任务判 succeeded），traceback 必须留档；复用
        # dispatcher 的落盘面（同一条 logs/task-failures.log，同一格式），
        # 局部导入避免 tasks↔executors 的模块级环。
        try:
            from tuner.tasks.dispatcher import _log_task_failure

            _log_task_failure(Path(deps.run_dir), context.task, exc)
        except Exception:  # noqa: BLE001 — 诊断面自身故障不拦降级
            pass
        degraded = _degraded_collect(context, deps, exc)
        if degraded is not None:
            return degraded
        raise


def _degraded_collect(
    context: RunnerContext, deps: ExecutorDeps, exc: BaseException
) -> TaskResult | None:
    """collect 自身异常时，用盘上合法结果完成收账；救不了返回 None。

    只做三件事：读 brief/spawn 记账 → 读并验 result.json → 生成与正常路径
    同形的 metrics（status/proposals/degraded_collect）。**不重复执行**
    提案装载、轮次用量复核等带副作用的步骤——那些要么已经跑过、要么
    可以在人工处置时补看盘上产物。
    """
    try:
        params = context.task.params
        slot = str(params.get("slot") or "")
        if not slot:
            return None
        macro_cycle = int(params.get("macro_cycle", 0))
        round_no = int(params.get("round_no", 0))
        workspace = (
            kernel_round_dir(Path(deps.run_dir), macro_cycle, round_no)
            if slot == pm.KERNEL_SLOT_KEY
            else domain_round_dir(Path(deps.run_dir), slot, macro_cycle, round_no)
        )
        brief = json.loads((workspace / BRIEF_FILE_NAME).read_text(encoding="utf-8"))
        record = read_spawn_record(workspace)
        if not isinstance(brief, dict) or record is None:
            return None
        result_path = Path(str(record.get("result_path") or ""))
        if not result_path.is_file():
            return None
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if not isinstance(result, dict):
            return None
        if verify_domain_result(brief, result):
            return None
        try:
            good, rejected = load_result_proposals(workspace, result)
        except Exception:  # noqa: BLE001 — 提案面只影响计数，不拦降级收账
            good, rejected = [], []
        reason = f"{type(exc).__name__}: {exc}"
        run_rel = _rel(deps, result_path)
        # 收账的"返回时世界干净"纪律在降级路径同样成立：清理/收割都做
        # best-effort（崩溃点很可能就在这里，再来一次失败也不再升级）。
        try:
            _cleanup_model_services(brief, deps.run_dir)
        except Exception:  # noqa: BLE001 — 清理失败降级，不拦降级收账
            pass
        try:
            reaped = reap_by_mark(str(record.get("reap_mark") or ""))
        except Exception:  # noqa: BLE001 — 收割失败只影响 reaped_pids 读数
            reaped = []
        _log_runtime(
            deps.run_dir,
            slot,
            phase="delivered",
            workspace=_rel(deps, result_path.parent),
            result_name=result_path.name,
            attempt=int(record.get("spawn_attempt") or 1),
            agent_status=result.get("status") if isinstance(result.get("status"), str) else None,
            detail=f"collect 异常，按盘上结果降级收账（{reason}）",
            proposals=len(good),
            proposals_rejected=rejected or None,
            degraded_collect=reason,
        )
        return succeeded(
            artifacts=[artifact(run_rel, "domain_result")],
            metrics={
                "status": result.get("status"),
                "proposals": len(good),
                "proposals_rejected": rejected,
                "reaped_pids": reaped,
                "pid": record.get("pid"),
                "degraded_collect": reason,
            },
            evidence=[{"path": run_rel, "fields": ["status", "proposals"]}],
        )
    except Exception:  # noqa: BLE001 — 降级失败就走原异常
        return None


def _collect_impl(context: RunnerContext, deps: ExecutorDeps) -> TaskResult:
    """收账一个域轮（``domain.collect``）。

    入：``context.task.params`` 需含 ``slot``／``macro_cycle``／``round_no``；
    支持 ``max_wait_s``（单次有界等待，缺省 :data:`DEFAULT_COLLECT_MAX_WAIT_S`）。
    出：终态三分——

    * **交卷**（result.json 在场）：JSON 解析 → ``verify_domain_result``
      （v1 轻校验面——schema 委托＋交付纪律，五裁⑤）→ 过＝succeeded
      （metrics 带 status/proposals〔好支数〕/proposals_rejected〔坏支
      拒收账〕供子状态机收账）；不过＝契约失败（验账错误逐条点名，
      metrics 带全量 ``validation_errors``）。
    * **无卷退出**（进程死且无 result）：失败（插件崩了/被杀没写卷），
      metrics 带 stdout 尾——排障不用猜。
    * **算子 agent 中断**（kernel 槽位、进程已死且 ``kernel_exit.json`` 判
      failed）：失败，``error`` 是人话块（:func:`kernel_failure_text`——第几次
      尝试、完成到第几轮、现场在哪、续跑从哪接），metrics 带 ``kernel_exit``
      全份；判定「重试换不出结果」时另带 ``human_required``
      （:func:`kernel_human_required`，协调器据它一败即停、不烧满熔断账）。
    * **预算到期但角色仍活着**：仅记录超过预算，继续等待角色自主收尾。
    * **仍在跑**（活着、没卷、max_wait 尽）：succeeded 带
      ``still_running``——机器层停 COLLECT 位下 tick 再派。

    **不设租约上限**（现行缺省）：``spawn.json`` 的 ``deadline_epoch``
    为 ``null`` 是合法形态，不按到期判定/报错，``lease_remaining_s`` 回
    ``None``；只有显式坏值仍按坏记账拒。

    所有终态路径都 **REAP 收割**（§3.1-3）：插件交卷后 daemonize 出去的
    子孙（vllm serve 常态）按标记收——返回时世界干净是收回序列（§3.2）
    的机器面前提。

    **崩恢复形态**：spine 死过重启也不怕——事实全在盘上（brief/spawn.json/
    result.json），进程判活走 pid（:func:`..state.reconcile._pid_alive`），
    租约（若有）走记账的 ``deadline_epoch``（墙钟不随重启漂；``null``＝无租约）。
    """
    params: dict[str, Any] = context.task.params
    slot = str(params.get("slot") or "")
    macro_cycle = int(params.get("macro_cycle", 0))
    round_no = int(params.get("round_no", 0))
    max_wait_s = float(params.get("max_wait_s", DEFAULT_COLLECT_MAX_WAIT_S))

    if not slot:
        return failed(
            "缺少 slot——收账要知道收到哪个域轮；派发参数带上 slot 后重派",
            ERROR_CONTRACT,
        )
    workspace = (
        kernel_round_dir(Path(deps.run_dir), macro_cycle, round_no)
        if slot == pm.KERNEL_SLOT_KEY
        else domain_round_dir(Path(deps.run_dir), slot, macro_cycle, round_no)
    )

    brief_path = workspace / BRIEF_FILE_NAME
    try:
        brief = json.loads(brief_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return failed(
            f"handoff_brief.json 读不出（{type(exc).__name__}: {exc}）——"
            "收账以盘上 brief 为对账基准，没有它验不了账；"
            "先跑 spawn 铺盘，再重派 collect",
            ERROR_CONTRACT,
        )
    if not isinstance(brief, dict):
        return failed(
            "handoff_brief.json 不是 JSON 对象——对账基准坏；"
            "核对盘上 spawn 产物后重派",
            ERROR_CONTRACT,
        )

    record = read_spawn_record(workspace)
    if record is None:
        return failed(
            f"spawn.json 记账缺失/坏（{workspace / SPAWN_FILE_NAME}）——"
            "没有 pid 与租约就无从判活与收队；先跑 spawn 铺盘，再重派 collect",
            ERROR_CONTRACT,
        )
    pid = record.get("pid")
    if not isinstance(pid, int):
        return failed(
            "spawn.json 缺 pid——记账不完整；核对 spawn.json 记账后重派",
            ERROR_CONTRACT,
        )
    result_path = Path(str(record.get("result_path") or ""))
    if not str(result_path):
        return failed(
            "spawn.json 缺 result_path——回账落点不明；核对记账后重派",
            ERROR_CONTRACT,
        )
    raw_deadline = record.get("deadline_epoch")
    if raw_deadline is None:
        # 不设租约上限（``lease_window_s=None`` 的记账形态）：deadline_epoch
        # 键在但值为 null。不做「缺口/坏值」报错——没有租约就没有到期判定，
        # 收队只看进程是否还活着。老记账里显式坏值仍按坏记账拒。
        deadline_epoch: float | None = None
    elif (
        isinstance(raw_deadline, bool)
        or not isinstance(raw_deadline, (int, float))
        or float(raw_deadline) <= 0.0
    ):
        # 旧记账仍校验形状，但不能驱动执行时限或终止动作。
        return failed(
            "spawn.json 坏 deadline_epoch（应为正 epoch 秒或 null＝不设租约）"
            "——核对/修好旧记账后重派",
            ERROR_CONTRACT,
        )
    else:
        deadline_epoch = float(raw_deadline)
    supervised = slot == pm.KERNEL_SLOT_KEY and record.get("kernel_exit_protocol") == 1
    verification = record.get("post_run_verification") or {}
    verify = bool(verification.get("enabled"))
    extra = getattr(context, "extra", {})

    # 有界轮询只观察进程退出；写出结果或预算到期均不结束活角色。
    deadline_wait = time.monotonic() + max(0.0, max_wait_s)
    # 轮询每步顺带 token 计量增量刷新（token_budget_design.md）：
    # 5s 粒度保持账面新鲜（world_checks 的每 tick 刷新是粗粒度兜底）；
    # fail-open——计量失败不碰 collect 语义。
    from tuner import token_meter
    from tuner import token_stop

    # 停牌梯:判定吃 meter 账面(fail-open);超限 → 落
    # token_stop.json(reap_mark 锚定),entry 侧看门狗 interrupt 收尾;
    # 标记落下后再给宽限窗,窗尽仍活 → 硬梯背书(kernel_stop 收队,它自己
    # 落 stopped-by.json 豁免标记)。停牌死经人工来源豁免链不占发车预算。
    grace_deadline: float | None = None
    while True:
        alive = _pid_alive(pid)
        if not alive:
            break
        try:
            token_meter.refresh(deps.run_dir)
        except Exception:  # noqa: BLE001 —— 观察面绝不拦收账主路径
            pass
        try:
            if grace_deadline is None:
                verdict = token_stop.should_stop(deps.run_dir)
                if verdict:
                    mark = token_stop.mark_stop(
                        deps.run_dir, workspace, str(record.get("reap_mark") or ""), slot,
                        verdict=verdict)
                    if mark is not None:
                        grace_deadline = time.monotonic() + token_stop.TOKEN_STOP_GRACE_S
            elif time.monotonic() >= grace_deadline and _pid_alive(pid):
                from tuner.kernel_stop import stop_domain_attempts
                stop_domain_attempts(deps.run_dir, source=token_stop.STOP_SOURCE)
        except Exception:  # noqa: BLE001 —— 停牌面绝不拦轮询主路径
            pass
        if time.monotonic() >= deadline_wait:
            break
        time.sleep(min(POLL_INTERVAL_S, max(0.1, deadline_wait - time.monotonic())))

    # ── 终态三分
    alive = _pid_alive(pid)
    if not alive:
        # 进程已死：最后一条在飞消息不会再有后续 chunk——终态收口落账
        # （幂等；失败不拦收账主路径）。
        try:
            token_meter.finalize(deps.run_dir)
        except Exception:  # noqa: BLE001
            pass
    if verify and not alive:
        cleanup_error = _cleanup_model_services(brief, deps.run_dir)
        if cleanup_error is not None:
            cleanup_error.metrics["human_required"] = "post_run_cleanup_pending"
            return cleanup_error
        mark = str(record.get("reap_mark") or "")
        reap_by_mark(mark)
        if any((_proc_environ(child) or {}).get(ENV_REAP_MARK) == mark and _pid_alive(child)
               for child in _reap_candidate_pids()):
            return succeeded(metrics={"still_running": True, "pid": pid, "cleaning_up": True})
        result = _collect_terminal(deps, params, workspace, brief_path, brief, record,
                                   pid, result_path, deadline_epoch, supervised, False,
                                   cleaned=True)
        metrics = result.metrics
        status = metrics.get("status")
        if metrics.get("lease_expired") or (metrics.get("kernel_exit") or {}).get("reason") == "timeout":
            terminal = "timeout"
        elif metrics.get("validation_errors") or metrics.get("result_unparseable") or (
            metrics.get("proposals_rejected") and not metrics.get("proposals")
        ):
            terminal = "delivery_rejected"
        elif result.ok and status in {"completed", "partial", "exhausted"} and not metrics.get("proposals"):
            terminal = "no_candidate"
        else:
            terminal = status or "failed"
        target = {}
        if verification.get("protocol") and result.ok and metrics.get("proposals") == 1:
            from tuner.executors.post_run_target import freeze

            try:
                target["target"] = freeze(deps.run_dir.resolve(), brief_path.resolve(), result_path.resolve())
            except (OSError, ValueError, KeyError, TypeError, IndexError, StopIteration) as exc:
                target["target_error"] = str(exc)
        metrics["post_run_book"] = {**verification, **target, "run_id": extra.get("run_id", deps.run_dir.name),
                                    "invocation_id": record["reap_mark"], "slot": slot,
                                    "terminal": terminal, "agent_status": status,
                                    "delivery_refs": [entry["path"] for entry in result.artifacts
                                                      if result.ok and entry.get("path")]}
        return result
    return _collect_terminal(deps, params, workspace, brief_path, brief, record,
                             pid, result_path, deadline_epoch, supervised, alive)


def _collect_terminal(deps, params, workspace, brief_path, brief, record,
                      pid, result_path, deadline_epoch, supervised, alive, *, timed_out=False, cleaned=False):
    slot = str(params.get("slot") or pm.KERNEL_SLOT_KEY)
    if brief.get("process", {}).get("round_budget"):
        from tuner.round_budget import refresh_usage
        try:
            refresh_usage(deps.run_dir, brief, terminal_reason=(
                "execution_failed" if not alive and not result_path.is_file() else None))
        except (ValueError, OSError, KeyError) as exc:
            return failed(f"轮次进度核验失败：{exc}——核对冻结配额与检查点后重提", ERROR_CONTRACT,
                          metrics={"validation_errors": [str(exc)]})
    # A kernel can write its proposal before SDK finalization or host review fails.
    # Wait for the entry's terminal outcome before accepting that file.
    if supervised and not alive:
        report = _kernel_exit(record, brief_path, deps)
        # 人工来源以盘上已写的报告为准（_stop_attempt 落盘的 stop_source；
        # fresh 的 observe_exit 观察不含它）——human_required 判据与 metrics
        # 用同一份，豁免面不分叉
        stopped_by = stopped_by_human_source(workspace, record)
        if stopped_by and not report.get("stop_source"):
            report["stop_source"] = stopped_by
        if report["state"] == "failed":
            if brief.get("process", {}).get("budget_control"):
                from tuner.budget import record as record_budget
                record_budget(deps.run_dir, slot, ended=True, reason="execution_failed")
            stderr_tail = _tail(Path(str(record["stderr_log"])))
            error_class = _classify_exit_without_result(stderr_tail)
            spawn_attempt = int(params.get("spawn_attempt") or 1)
            human_required = kernel_human_required(
                report,
                workspace=workspace,
                spawn_attempt=spawn_attempt,
                error_class=error_class,
            )
            # 121 刀 1a：agent 被杀/崩恰走本出口——它起的远端部署不随进程
            # 死（本地 reap 够不着 ssh/docker 面），重派即 gpus_busy 连撞。
            # 此前本出口是 collect 三路里唯一没挂清理的；回执制 fail-soft：
            # 清理失败保留 kernel 失败本体，并阻止下一次交割。
            cleanup_receipt = _stop_domain_services(brief, deps.run_dir)
            cleanup_pending = cleanup_receipt is not None and not cleanup_receipt["stopped"]
            if cleanup_pending:
                human_required = "kernel_service_cleanup_pending"
            _log_runtime(
                deps.run_dir,
                slot,
                phase="failed",
                workspace=_rel(deps, workspace),
                result_name=result_path.name,
                attempt=spawn_attempt,
                error_class=error_class,
                error=kernel_failure_text(
                    report,
                    workspace=workspace,
                    spawn_attempt=spawn_attempt,
                    stderr_log=str(record["stderr_log"]),
                ),
                kernel_exit={
                    key: report.get(key)
                    for key in ("reason", "message", "last_completed_round",
                                "stop_source")
                    if report.get(key) is not None
                },
                **({"stopped_by_human": stopped_by} if stopped_by else {}),
                stderr_tail=stderr_tail,
            )
            return failed(
                kernel_failure_text(
                    report,
                    workspace=workspace,
                    spawn_attempt=spawn_attempt,
                    stderr_log=str(record["stderr_log"]),
                ),
                error_class,
                metrics={"kernel_exit": report, "exit_without_result": not result_path.is_file(),
                         "pid": pid, "reaped_pids": [] if cleanup_pending else reap_by_mark(str(record["reap_mark"])),
                         "stdout_tail": _tail(Path(str(record["stdout_log"]))), "stderr_tail": stderr_tail,
                         **({"service_cleanup": cleanup_receipt} if cleanup_receipt is not None else {}),
                         **({"stopped_by_human": stopped_by} if stopped_by else {}),
                         **({"human_required": human_required} if human_required else {})},
            )
    from tuner.budget import record as record_budget
    if budget_control := brief.get("process", {}).get("budget_control"):
        record_budget(deps.run_dir, slot, ended=not alive,
                      reason="execution_failed" if not alive and not result_path.is_file() else None)
    if result_path.is_file() and not alive:
        return _collect_result(
            brief,
            result_path,
            pid=pid,
            record=record,
            deps=deps,
            cleaned=cleaned,
        )

    if not alive:
        # 无卷退出：REAP 照做（死主进程也可能留着 daemonize 的子孙）
        cleanup_failure = None if cleaned else _cleanup_model_services(brief, deps.run_dir)
        if cleanup_failure is not None and brief.get("domain") == "kernel":
            return cleanup_failure
        reaped = reap_by_mark(str(record.get("reap_mark") or ""))
        # 人工来源核对：停机收队动过手会留痕迹（非 kernel 域＝stopped-by.json
        # 标记；kernel 域＝盘上退出报告的 stop_source；reap_mark/attempt_id
        # 对得上才算）——这类死亡不占发车预算、不进熔断账（死因是人的动作，
        # 不是失败模式）
        marker = read_stop_marker(workspace, record)
        stopped_by = (marker or {}).get("source") or stopped_by_human_source(
            workspace, record
        )
        if cleanup_failure is not None:
            return cleanup_failure
        stderr_tail = _tail(Path(str(record.get("stderr_log") or "")))
        error_class = _classify_exit_without_result(stderr_tail)
        _log_runtime(
            deps.run_dir,
            slot,
            phase="failed",
            workspace=_rel(deps, workspace),
            result_name=result_path.name,
            attempt=int(record.get("spawn_attempt") or 1),
            error_class=error_class,
            error=(
                f"插件进程退出但未交回账件（pid={pid}，{result_path} 不在场）——"
                "崩溃或被外部收割，域轮无产物"
            ),
            **({"stopped_by_human": stopped_by} if stopped_by else {}),
            stderr_tail=stderr_tail,
        )
        return failed(
            f"插件进程退出但未交回账件（pid={pid}，{result_path} 不在场）——"
            "崩溃或被外部收割，域轮无产物。stdout/stderr 尾见 metrics"
            "（完整日志在 spawn.stdout.log/spawn.stderr.log）",
            error_class,
            metrics={
                "exit_without_result": True,
                "pid": pid,
                "reaped_pids": reaped,
                **({"stopped_by_human": stopped_by} if stopped_by else {}),
                "stdout_tail": _tail(Path(str(record.get("stdout_log") or ""))),
                "stderr_tail": stderr_tail,
            },
        )

    # 仍在跑：有界等待尽，交还机器层（下 tick 再派——幂等复用对此任务
    # 不成立，见模块 docstring 的派发纪律）。账面顺一次刷新——agent 内部
    # 进度（工作区 state.json）此时可能已推进，重渲染让 running 条带着
    # 最新进度面。
    refresh(deps.run_dir, slot)
    return succeeded(
        metrics={
            "still_running": True,
            "pid": pid,
            "result_path": str(result_path),
            "lease_remaining_s": (
                max(0.0, deadline_epoch - time.time())
                if deadline_epoch is not None
                else None
            ),
            "budget_exceeded": time.time() >= (budget_control.get("deadline_epoch") or float("inf")) if budget_control else False,
            "budget_observation_only": True,
        }
    )


def _kernel_runtime_install_error(
    brief: dict[str, Any], result: dict[str, Any], deps: ExecutorDeps
) -> str | None:
    if brief.get("domain") != "kernel" or result.get("status") not in {"completed", "partial"}:
        return None
    refs = result.get("proposals")
    if not isinstance(refs, list) or not refs:
        return None
    try:
        from domain_agents.kernel.artifacts import relative_path
        from domain_agents.kernel.context import KernelContext
        from domain_agents.kernel.contracts import read_json
        from domain_agents.kernel.runtime_install import verify_installed

        context = KernelContext.from_brief(brief, Path(deps.run_dir))
        for ref in refs:
            proposal = read_json(relative_path(context.workspace, ref))
            change = proposal.get("change") if isinstance(proposal, dict) else None
            if isinstance(change, dict) and change.get("files"):
                verify_installed(context, result, proposal)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return str(exc)
    return None


def _collect_result(
    brief: dict[str, Any],
    result_path: Path,
    *,
    pid: int,
    record: dict[str, Any],
    deps: ExecutorDeps,
    cleaned: bool = False,
) -> TaskResult:
    """交卷路径：验账（§3 ①-④）→ REAP → 成败归一。"""
    cleanup_failure = None if cleaned else _cleanup_model_services(brief, deps.run_dir)
    if cleanup_failure is not None and brief.get("domain") == "kernel":
        return cleanup_failure
    reaped = reap_by_mark(str(record.get("reap_mark") or ""))
    slot = str(brief.get("domain") or "")
    if cleanup_failure is not None:
        return cleanup_failure
    try:
        raw = result_path.read_text(encoding="utf-8")
    except OSError as exc:
        _log_runtime(
            deps.run_dir, slot, phase="failed",
            workspace=_rel(deps, result_path.parent),
            result_name=result_path.name,
            attempt=int(record.get("spawn_attempt") or 1),
            error_class=ERROR_SCRIPT,
            error=f"result.json 读不出（{type(exc).__name__}: {exc}）",
        )
        return failed(
            f"result.json 读不出（{type(exc).__name__}: {exc}）", ERROR_SCRIPT
        )
    try:
        result = json.loads(raw)
    except ValueError as exc:
        _log_runtime(
            deps.run_dir, slot, phase="failed",
            workspace=_rel(deps, result_path.parent),
            result_name=result_path.name,
            attempt=int(record.get("spawn_attempt") or 1),
            error_class=ERROR_SCRIPT,
            error=(
                f"result.json 不是合法 JSON（{exc}）——半写的卷"
                "（插件被杀在 flush 中途）或垃圾输出"
            ),
        )
        return failed(
            f"result.json 不是合法 JSON（{exc}）——半写的卷（插件被杀在 flush "
            "中途）或垃圾输出；机器层裁重跑或换轮",
            ERROR_SCRIPT,
            metrics={"result_unparseable": True, "tail": raw[-400:]},
        )
    if not isinstance(result, dict):
        _log_runtime(
            deps.run_dir, slot, phase="failed",
            workspace=_rel(deps, result_path.parent),
            result_name=result_path.name,
            attempt=int(record.get("spawn_attempt") or 1),
            error_class=ERROR_SCRIPT,
            error=f"result.json 不是 JSON 对象（{type(result).__name__}）",
        )
        return failed(
            f"result.json 不是 JSON 对象（{type(result).__name__}）",
            ERROR_SCRIPT,
            metrics={"result_unparseable": True},
        )

    errors = verify_domain_result(brief, result)
    if errors:
        _log_runtime(
            deps.run_dir, slot, phase="failed",
            workspace=_rel(deps, result_path.parent),
            result_name=result_path.name,
            attempt=int(record.get("spawn_attempt") or 1),
            error_class=ERROR_CONTRACT,
            error=(
                "回账件验账不过（整份拒收）："
                + "；".join(f"{e.field}: {e.message}" for e in errors[:6])
            ),
            agent_status=result.get("status")
            if isinstance(result.get("status"), str)
            else None,
        )
        return failed(
            "回账件验账不过（§3 ①-④，整份拒收——半可信的回账比没有回账危险）；"
            "域代理按 validation_errors 逐条修齐后重提："
            + "；".join(f"{e.field}: {e.message}" for e in errors[:6]),
            ERROR_CONTRACT,
            metrics={
                "validation_errors": [f"{e.field}: {e.message}" for e in errors],
                "reaped_pids": reaped,
                "pid": pid,
            },
        )

    kernel_install_error = _kernel_runtime_install_error(brief, result, deps)
    if kernel_install_error:
        message = (
            "kernel 交付携带源码改动，但运行补丁未确认安装："
            f"{kernel_install_error}"
        )
        _log_runtime(
            deps.run_dir, slot, phase="failed",
            workspace=_rel(deps, result_path.parent),
            result_name=result_path.name,
            attempt=int(record.get("spawn_attempt") or 1),
            error_class=ERROR_CONTRACT,
            error=message,
            agent_status=result.get("status")
            if isinstance(result.get("status"), str)
            else None,
        )
        return failed(
            message + "；需在 kernel 交付阶段完成 review 与 runtime-install.json 安装后重提",
            ERROR_CONTRACT,
            metrics={"validation_errors": [kernel_install_error],
                     "runtime_install": "unverified"},
        )

    from tuner.round_budget import verify_usage, record_usage
    try:
        usage = verify_usage(deps.run_dir, brief, result)
        if usage is not None:
            record_usage(deps.run_dir, brief["domain"], usage)
    except (ValueError, OSError, KeyError) as exc:
        return failed(f"round budget verification failed: {exc}——核对原配额、检查点和引用证据，修复 round_usage 后重提，勿重置计数", ERROR_CONTRACT,
                      metrics={"validation_errors": [str(exc)]})
    if brief.get("process", {}).get("budget_control"):
        # 别名导入：``record`` 是 spawn 记账参数（dict），裸导入同名函数会把
        # 局部名覆盖成函数，本函数后段 ``record.get("spawn_attempt")`` 就会
        # 抛 ``AttributeError: 'function' object has no attribute 'get'``
        # （gpt-oss run 两次域末 collect 崩溃的根因）。
        from tuner.budget import record as record_budget

        record_budget(deps.run_dir, brief["domain"], ended=True, reason=(usage or {}).get("shortfall_reason") or result.get("status"))
    claimed = result.get("claimed_summary") or {}
    # 五裁② 路径制装载：proposals 是产物件路径——好支计数与坏支拒收账
    # 经装载器单源取（verify 只报整份级 fatal，逐支拒收在这里记 metrics，
    # 坏一支拒一支不拦整轮）
    workspace = Path(
        str(((brief.get("process") or {}).get("workspace_dir")) or "")
    )
    good, rejected = load_result_proposals(workspace, result)
    run_rel = _rel(deps, result_path)
    from tuner.state.kernel_best import observe_kernel_best
    observed_best = observe_kernel_best(deps.run_dir, brief, result, good)
    # 量化底座（11-25）：quant 交卷后把权重路径落成 run 级单源，后续 role 的
    # brief 从 ``state/delivered-model.json`` 读。**判据是有没有 config_snapshot
    # 提案**（而不是看 status）——result schema 已规定负结果零提案，按提案判
    # 与交付纪律同源，也不会把"配额到头但盘上有权重"的轮丢掉。
    # 核账不过＝记"未交付"，回落 FP 底座继续跑链（用户裁 D2-A），不拦本轮收账。
    delivery_metrics: dict[str, Any] = {}
    if brief.get("domain") == "quant" and any(
        item.get("kind") == "config_snapshot" for item in good
    ):
        delivery_metrics["model_delivery"] = _quant_model_delivery(
            brief, good, deps
        )
    # 域交付的生效配方（<workspace>/hyperparam-resolved.json）存在则拷进
    # state/hyperparam-resolved.json 供 FINAL_BENCH 使用；缺席只记账，不拦收账。
    delivery_metrics["effective_recipe"] = _promote_effective_recipe(workspace, deps.run_dir)
    # 运行态账（用户实时查看面）：正常交卷——agent 自申报终态＋提案面＋
    # **申报**收益（claimed_summary 是 agent 自报，非脊柱判定；脊柱实测列
    # 由渲染面实时读 post-run-verification/ 回执，不在此混记）
    claimed_delta = claimed.get("claimed_e2e_delta_pct")
    claimed_delta = (
        claimed_delta
        if isinstance(claimed_delta, (int, float))
        and not isinstance(claimed_delta, bool)
        else None
    )
    status_text = result.get("status")
    detail_bits = [f"agent 交卷（{status_text or '无申报态'}）"]
    if good:
        detail_bits.append(f"提案 {len(good)} 支")
    if claimed_delta is not None:
        detail_bits.append(f"声明增量 {claimed_delta:+.2f}%")
    # needs_input 是 agent 停下来向人提问——具体因（缺什么依赖/卡占用…）在
    # result 的 status_detail 里，入账 error 字段：pane 的运行态小节按问题
    # 行渲染时一并显示，用户不用开文件。
    status_detail = result.get("status_detail")
    status_detail = status_detail if isinstance(status_detail, str) else None
    _log_runtime(
        deps.run_dir,
        slot,
        phase="delivered",
        workspace=_rel(deps, result_path.parent),
        result_name=result_path.name,
        attempt=int(record.get("spawn_attempt") or 1),
        agent_status=status_text if isinstance(status_text, str) else None,
        detail=" · ".join(detail_bits),
        proposals=len(good),
        proposals_rejected=rejected or None,
        claimed_e2e_delta_pct=claimed_delta,
        claimed_vs=claimed.get("claimed_vs"),
        **({"error": status_detail} if status_detail else {}),
    )
    return succeeded(
        artifacts=[artifact(run_rel, "domain_result")],
        metrics={
            "status": result.get("status"),
            "proposals": len(good),
            "proposals_rejected": rejected,
            "best_proposal_id": claimed.get("best_proposal_id"),
            "claimed_e2e_delta_pct": claimed.get("claimed_e2e_delta_pct"),
            "reaped_pids": reaped,
            "pid": pid,
            **delivery_metrics,
            **({"workflow_best": observed_best} if observed_best is not None else {}),
        },
        evidence=[
            {"path": run_rel, "fields": ["status", "proposals"]}
        ],
    )


def _promote_effective_recipe(workspace: Path, run_dir: Path, slot: str = "hyperparam") -> dict[str, Any]:
    """域交付了 ``<slot>-resolved.json`` 就登记到 ``state/``；否则什么都不做。"""
    name = f"{slot}-resolved.json"
    source = Path(workspace) / name
    if not source.is_file():
        return {"promoted": False, "reason": "no_effective_recipe"}
    try:
        doc = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(doc, dict) or not doc:
            raise ValueError("not a non-empty JSON object")
        from tuner.state.artifacts import atomic_write_json

        atomic_write_json(Path(run_dir) / "state" / name, doc)
    except (OSError, ValueError) as exc:
        return {"promoted": False, "reason": f"invalid_effective_recipe: {exc}"}
    return {"promoted": True}


def _quant_model_delivery(
    brief: dict[str, Any], proposals: Sequence[dict[str, Any]], deps: ExecutorDeps
) -> dict[str, Any]:
    """quant 交卷后的底座落地（B3，11-25）。

    出：记账摘要 ``{ok, model_path?, artifact_mode?, files?, reason?}``——写进
    collect 任务的 metrics。核账不过不失败本轮收账：按用户裁 D2-A 回落 FP 底座
    继续跑链，原因留在 metrics 里可查（终报据此点名"未启用量化底座"）。
    """
    from tuner import delivery

    workspace = Path(str(((brief.get("process") or {}).get("workspace_dir")) or ""))
    cycle = brief.get("cycle") or {}
    try:
        candidate, reason = delivery.candidate_from(
            workspace,
            proposals,
            quantization=delivery.quantization_from(deps.run_dir),
        )
        if candidate is None:
            return {"ok": False, "reason": reason}
        record = delivery.promote(
            deps.run_dir,
            slot=str(brief.get("domain") or "quant"),
            macro_cycle=int(cycle.get("macro_cycle") or 0),
            invocation=int(cycle.get("round") or 1),
            candidate=candidate,
            origin={
                "slot": str(brief.get("domain") or "quant"),
                "brief_id": brief.get("brief_id"),
                "result_path": str(
                    (brief.get("process") or {}).get("result_path") or ""
                ),
            },
        )
    except (delivery.DeliveryError, OSError, ValueError, TypeError, KeyError) as exc:
        return {"ok": False, "reason": f"{type(exc).__name__}: {exc}"}
    return {
        "ok": True,
        "model_path": record["model_path"],
        "artifact_mode": record["artifact_mode"],
        "files": len(record["files_sha256"]),
        "tokenizer_included": record["tokenizer_included"],
    }


def _tail(path: Path, limit: int = 2000) -> str:
    """读日志尾（排障面；读不到回空串——诊断失败不挡结论）。"""
    try:
        return path.read_text(encoding="utf-8", errors="replace")[-limit:]
    except OSError:
        return ""
