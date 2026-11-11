"""刀A 耐久探针（v7 S1-8）：五查第三查——卡与端口的结构化探针。

**定位**（开发计划 §S1-8 原文）：查卡/查端口从 shell 碎片收成单一入口、输出
结构化 JSON。它是 **tick 五查**（设计档 §3「每 tick：五查(世界重推导)→…」）
的第三查「卡与端口现占」的取数面——现网该查只在 PREFLIGHT 一次（S2a 接线后
每 tick 重查），本模块先落取数体，接线刀在 S2a。

**为什么是库模块不是执行器**：五查是 tick 的世界重推导，不是 agent 行动——
不进 ``_MODULES``、不 register 任何 action（S1 收口门「老路径零 diff」的
同款纪律：生产不可见，接线窗才挂）。S2a 接线时的消费形态＝五查结果以
additive 新键进 ``freeze_predicate_inputs`` 快照（谓词冻结规范 C4）。

**耐久（fail-soft，探针自己不能成为故障源）**：探针是「世界怎么样」的取数
面，它自己失败只说明「这次没探到」，不说明「卡没了／端口被占」。任何
失败（命令不在 PATH／执行异常／退出码非零／解析不出器件）都落进结构化的
``reason``，**从不抛异常**——判定层（S2a 的新查失败出口一律 BLOCKED 可解
除停车）看到的是「探针没探到」的事实，而不是探针炸了 tick。

**单源纪律**：

* 卡面解析复用 :func:`state.health.parse_npu_smi`——解析器只有一份，
  probe 不另抄（两份表格解析器＝列数漂移时一面修了一面没修）；
* 端口面镜像 :func:`executors.env._port_available` 的**实际绑定判据**（绑
  定失败是确定的，进程表不一定可见）——S1 阶段按「老路径零 diff」不回改
  env.py，两份并存到 S2a 接线刀收编为单源。**S2a 已收编**：判据体在本模块，
  env._port_available 委托过来（预检 PF-5 与五查查3 同一份判据）。
"""

from __future__ import annotations

import shutil
import socket
from datetime import datetime, timezone
from typing import Any, Callable, Iterable

from msagent.tuner_orchestrator.state.health import parse_npu_smi

__all__ = [
    "port_bind_available",
    "probe_cards",
    "run_probe",
]

# 命令执行回调：与 state.health 的 runner 同形（便于单测注入假 npu-smi 输出；
# 缺省用 subprocess，超时/执行异常由调用方按「未采到」记——见 state.health。
CommandRunner = Callable[[list[str]], tuple[int, str, str]]

# 只读查询命令，与 state.health._sample_npu 同一实参（固定字面量，非注入源）
_NPU_SMI_CMD = ["npu-smi", "info"]


def _now() -> str:
    """出：当前 UTC 时刻（ISO 形态——全仓账本时间戳同一形态）。"""
    return datetime.now(timezone.utc).isoformat()


def port_bind_available(port: int) -> bool:
    """入：``port`` 端口号。出：该端口当前是否可绑定。

    判据＝实际绑定（``executors.env._port_available`` 的镜像，判据注释照录）：
    以实际绑定判断而非查进程表——端口可能被本机其他用户的进程占用，进程表
    不一定可见，而绑定失败是确定的。
    """
    if port <= 0:
        return False
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def probe_cards(runner: CommandRunner | None = None) -> dict[str, Any]:
    """探一次 NPU 卡面。出：结构化卡面（**从不抛异常**）。

    形状::

        {
            "available": bool,     # npu-smi 可执行且解析出 ≥1 器件
            "reason": str | None,  # available=False 时的一句话说为什么
            "devices": [...],      # parse_npu_smi 的器件列表（原样）
            "count": int,          # 解析出的器件数
        }

    失败面全枚举（都是「没探到」不是「探到坏」）：``npu-smi`` 不在 PATH／
    执行异常／退出码非零／输出解析不出器件行。器件自报 health 不好是**探到
    的坏**（devices 里有原样记录），由消费方判读，不影响 ``available``。
    """
    unavailable: dict[str, Any] = {
        "available": False,
        "reason": None,
        "devices": [],
        "count": 0,
    }
    if shutil.which("npu-smi") is None:
        unavailable["reason"] = "npu-smi 不在 PATH 上，卡面未探到"
        return unavailable
    try:
        code, out, err = (runner or _run_command)(_NPU_SMI_CMD)
    except Exception as exc:  # 探针失败＝未采到，不是故障——不抛
        unavailable["reason"] = f"npu-smi 执行异常（{type(exc).__name__}: {exc}）"
        return unavailable
    if code != 0:
        tail = (err or out or "")[-200:]
        unavailable["reason"] = f"npu-smi 返回 {code}，卡面未探到：{tail}"
        return unavailable
    devices = parse_npu_smi(out)
    if not devices:
        unavailable["reason"] = "npu-smi 输出未能解析出器件行，卡面未探到"
        return unavailable
    return {
        "available": True,
        "reason": None,
        "devices": devices,
        "count": len(devices),
    }


def run_probe(
    ports: Iterable[int], runner: CommandRunner | None = None
) -> dict[str, Any]:
    """刀A 单一入口：一次探齐卡面＋端口面。出：结构化 JSON（**从不抛异常**）。

    形状::

        {
            "probed_at": "<ISO 时刻>",
            "cards": {...},          # probe_cards 的结构
            "ports": [               # 按入参顺序逐口探
                {"port": 8007, "bindable": true},
                {"port": 8008, "bindable": false, "error": "..."},  # 探针异常时
            ],
        }

    每口独立 fail-soft：某口绑定探针异常只记该口 ``bindable=False``＋
    ``error``，不拖垮其余口与卡面。消费方（S2a tick 五查）拿到的永远是
    完整形状——「探针没探到」与「探到被占」在结构里分得开，BLOCKED 的
    出口判定（可解除停车）才不会被探针自身的故障形态污染。

    fail-soft 的边界＝探针自身的 IO（npu-smi 执行、socket 绑定）；入参
    形态错是调用方 bug，让它当场炸（与 :func:`state.health.sample_health`
    同一口径——采样失败不抛，类型垃圾不吞）。
    """
    probed_at = _now()
    cards = probe_cards(runner)
    port_rows: list[dict[str, Any]] = []
    for port in ports:
        row: dict[str, Any] = {"port": port, "bindable": False}
        try:
            row["bindable"] = port_bind_available(port)
        except Exception as exc:  # 单口失败不拖垮整份探针
            row["error"] = f"{type(exc).__name__}: {exc}"
        port_rows.append(row)
    return {"probed_at": probed_at, "cards": cards, "ports": port_rows}


def _run_command(argv: list[str]) -> tuple[int, str, str]:
    """入：``argv`` 命令行。出：``(返回码, stdout, stderr)``。

    与 :func:`state.health._run_command` 同一形态（只读查询命令、超时按失败
    处理由调用方记「未探到」）——不 import 复用是刻意的：health 的该函数是
    模块私有下划线面，probe 保持自己的私有同名件，S2a 收编时一并归位。
    **S2a 核后暂缓归位**：两份的错误契约不同（health 超时→124/「超时」，
    此处超时/异常→1/异常名），归一必改一侧的失败面——那属诊断面批，不进
    S2 行为等价批；两处各自钉有测试，漂移有哨兵。
    """
    import subprocess

    try:
        completed = subprocess.run(  # noqa: S603 - 固定只读查询命令
            argv,
            capture_output=True,
            text=True,
            timeout=30,
        )
        return completed.returncode, completed.stdout, completed.stderr
    except Exception as exc:
        return 1, "", f"{type(exc).__name__}: {exc}"
