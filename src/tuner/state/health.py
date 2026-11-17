"""环境健康采样：只读地回答"现在的环境还能不能产出可比的数字"。

**目的不是"环境坏了没人管"，而是防环境变慢被误判为优化无效。** 温度降频、磁盘将满、
服务内存膨胀都会让复测偏低；若不识别，DECIDE 会判 ``stop_no_gain``——**而那与真相
正好相反**：不是这个优化没用，是这次测量不可信。两者的处置完全不同。

三档，不是两档：

===========  ==================================================================
``hard``     继续下去没有意义（磁盘将满、器件自报不健康、温度超硬上限）→ ``BLOCKED_ENV``
``soft``     数字还能出，但**不该用来下结论**（温度进降频区、服务 RSS 显著增长）
``unknown``  **没采到**（命令不存在、格式不认、平台不支持）
===========  ==================================================================

**"没采到"必须与"正常"分开。** 这是本工程反复踩的同一个坑："没在缺失列表里 ≠ 存在"。
若采样失败静默算作健康，那么在最该提醒的时候（环境异常常伴随工具异常）它恰好什么都
不说。故 :class:`HealthSample` 把 unknown 单列，并由上层如实上报。

**soft 档在本批次没有消费方，这是声明过的。** 它是批次 2（E2E 前环境快照 → 判
``comparable=false``）的输入：那条路要先有快照可比，才能说"这次不可比"。在批次 2
落地前，soft 档只进 ``state/health.json`` 与 reconcile 事件，**不参与任何判定**。
写下这句话的作用是让它成为"声明为诊断专用"而非"算出了诊断又扔掉"。

**全部只读。** ``npu-smi info`` 是查询命令；本模块不启停任何进程，也不按名字杀进程
（控制面自身的 argv 里就带 vllm，``pkill -f`` 那类写法会自杀）。
"""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

__all__ = [
    "DISK_FREE_MIN_GB",
    "DISK_FREE_WARN_GB",
    "HEALTH_HISTORY_MAX",
    "HEALTH_REL_PATH",
    "NPU_TEMP_HARD_C",
    "NPU_TEMP_WARN_C",
    "RSS_GROWTH_WARN_RATIO",
    "HealthSample",
    "parse_npu_smi",
    "read_rss_mb",
    "sample",
]

# 磁盘可用空间：低于 MIN 判硬阻塞（采集件与日志写不下去，后面每一步都会失败），
# 低于 WARN 记软告警（还能写，但大的采集可能半途而废）
DISK_FREE_MIN_GB = 5.0
DISK_FREE_WARN_GB = 20.0

# 温度：WARN 是降频区的保守下界（进了这个区间数字就不可比了），HARD 是器件保护阈
# 附近。两个阈值都按"宁可多报一次不可比，不要少报一次"取——漏报的代价是把一个有效
# 优化判成无收益并据此收手，而误报的代价只是多测一轮
NPU_TEMP_WARN_C = 85.0
NPU_TEMP_HARD_C = 100.0

# 服务常驻内存相对首个样本的增长倍数。显存/内存持续增长会让后面轮次的吞吐逐轮下降，
# 表现与"优化无效"一致
RSS_GROWTH_WARN_RATIO = 1.5

# 采样快照的落点与保留条数。保留历史才能算"相对第一次"的增长——单点读数无法区分
# "一直这么大"与"涨上来的"
HEALTH_REL_PATH = "state/health.json"
HEALTH_HISTORY_MAX = 20

_NPU_SMI_TIMEOUT_SEC = 20

# `npu-smi info` 每个器件占两行。第一行：NPU 号、名称、Health、Power(W)、Temp(C)；
# 第二行：Chip 号〔、Phy-ID〕、Bus-Id、AICore(%)、Memory-Usage、HBM-Usage。
# 列数随版本有增减，故只锚定前几列并容忍行尾多出的内容——**写死整行格式会在换一个
# CANN 版本时静默解析不出，而那时表现是"采不到"而非报错**。
#
# 多 chip 形态（npu-smi 26.1.1 实测，Ascend910 一板两 chip）两处与单 chip 不同，
# 两处都曾静默误判：
#   ①第二行多一列 Phy-ID（``| 0     0 | 0000:9D:00.0 | …``）——BODY 旧式要求
#     chip 号后紧跟竖线，匹配不上，于是 HBM/AICore 整族采不到；更糟的是该行
#     转而被 HEAD 匹配成"另一个器件"：Phy-ID 当 name、**Bus-Id 当 Health**，
#     于是每块 chip 都伪装成一个"自报不健康"的器件（真机 INIT 直接 BLOCKED_ENV，
#     报文列出一串 `NPU 1=0000:9F:00.0` 式的"健康值"）。
#     单 chip 形态碰不到：那边第二行第一格后紧跟竖线，HEAD 的 name 格无字可吃。
#     挡法落在 **health 格**而非 name 格——器件名可以数字开头（``910B4`` 实见），
#     能稳定区分两种行的是第二格：Health 是单词，Bus-Id 带冒号点号。
#   ②同板第二块 chip 的 Power 显示 ``-``（功率是整板读数，不逐 chip 报）——
#     旧式只容 N/A，于是一半真器件行匹配失败被丢。power/temp/aicore 一律容 ``-``。
_DEVICE_HEAD = re.compile(
    r"^\|\s*(?P<id>\d+)\s+(?P<name>\S+)\s*\|"
    r"\s*(?P<health>N/A|[A-Za-z][\w-]*)\s*\|"
    r"\s*(?P<power>[\d.]+|N/A|-)\s+(?P<temp>[\d.]+|N/A|-)"
)
_DEVICE_BODY = re.compile(
    r"^\|\s*(?P<chip>\d+)(?:\s+(?P<phy>\d+))?\s*\|\s*(?P<bus>[\w:.]+)\s*\|"
    r"\s*(?P<aicore>[\d.]+|N/A|-)\s+(?P<mem_used>\d+)\s*/\s*(?P<mem_total>\d+)"
    r"\s+(?P<hbm_used>\d+)\s*/\s*(?P<hbm_total>\d+)"
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class HealthSample:
    """一次采样的结果。

    ``values`` 是原始读数（供批次 2 比快照、供人工核对）；三档结论分列。
    """

    sampled_at: str = field(default_factory=_now)
    values: dict[str, Any] = field(default_factory=dict)
    hard: list[str] = field(default_factory=list)
    soft: list[str] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)

    @property
    def warnings(self) -> list[str]:
        """出：全部告警（硬 + 软），供 ``ReconcileReport.health_warnings``。

        unknown 不算告警：它是"没测到"，报成告警会让真告警被噪声淹没；它单独上报。
        """
        return [*self.hard, *self.soft]

    def to_dict(self) -> dict[str, Any]:
        """出：可序列化字典（落 ``state/health.json`` 与进事件）。"""
        return {
            "sampled_at": self.sampled_at,
            "values": self.values,
            "hard": self.hard,
            "soft": self.soft,
            "unknown": self.unknown,
        }


def sample(
    run_dir: Path,
    *,
    service_pid: int | None = None,
    baseline_rss_mb: float | None = None,
    runner: Callable[[list[str]], tuple[int, str, str]] | None = None,
) -> HealthSample:
    """采一次环境健康。

    入：``run_dir`` run 目录（磁盘水位看它所在卷）、``service_pid`` 推理服务进程号
    （给 None 则 RSS 记 unknown）、``baseline_rss_mb`` 本服务最早一次的 RSS 读数
    （给 None 则不判增长）、``runner`` 执行外部命令的回调（便于单测注入；缺省用
    :mod:`subprocess`）。
    出：:class:`HealthSample`。

    **不抛异常**：采样是诊断，它自己失败不该中断 tick。任何一项失败都落进 unknown。
    """
    result = HealthSample()
    _sample_disk(run_dir, result)
    _sample_npu(result, runner or _run_command)
    _sample_service(service_pid, baseline_rss_mb, result)
    return result


def _sample_disk(run_dir: Path, result: HealthSample) -> None:
    """磁盘水位。入：``run_dir``、``result``。出：无（就地累积）。"""
    try:
        usage = shutil.disk_usage(run_dir)
    except OSError as exc:
        result.unknown.append(f"磁盘水位未采到（{type(exc).__name__}）")
        return
    free_gb = usage.free / (1024**3)
    result.values["disk_free_gb"] = round(free_gb, 2)
    if free_gb < DISK_FREE_MIN_GB:
        result.hard.append(
            f"磁盘可用空间 {free_gb:.1f}GB < {DISK_FREE_MIN_GB}GB，"
            "采集件与日志将写不下去"
        )
    elif free_gb < DISK_FREE_WARN_GB:
        result.soft.append(
            f"磁盘可用空间 {free_gb:.1f}GB < {DISK_FREE_WARN_GB}GB，大的采集可能半途而废"
        )


def _sample_npu(
    result: HealthSample, runner: Callable[[list[str]], tuple[int, str, str]]
) -> None:
    """NPU 温度、功率、显存与器件自报健康。

    入：``result``、``runner`` 命令执行回调。出：无（就地累积）。

    **报最差的那一个器件**，不报平均：平均会把一张降频的卡摊薄到看不出，而复测只要
    有一张卡降频，数字就不可比了。
    """
    if shutil.which("npu-smi") is None:
        result.unknown.append("npu-smi 不在 PATH 上，NPU 温度与功率未采到")
        return
    try:
        code, out, err = runner(["npu-smi", "info"])
    except Exception as exc:  # 采样失败是诊断失败，不是故障
        result.unknown.append(f"npu-smi 执行失败（{type(exc).__name__}: {exc}）")
        return
    if code != 0:
        result.unknown.append(
            f"npu-smi 返回 {code}，NPU 读数未采到：{(err or out or '')[-200:]}"
        )
        return

    devices = parse_npu_smi(out)
    if not devices:
        # 格式不认得时必须说出来：这正是"采不到"伪装成"正常"的入口
        result.unknown.append("npu-smi 输出未能解析出器件行，NPU 读数未采到")
        return

    result.values["npu_devices"] = devices
    temps = [d["temp_c"] for d in devices if d.get("temp_c") is not None]
    if temps:
        hottest = max(temps)
        result.values["npu_temp_max_c"] = hottest
        if hottest >= NPU_TEMP_HARD_C:
            result.hard.append(f"NPU 最高温度 {hottest:.0f}℃ ≥ {NPU_TEMP_HARD_C:.0f}℃")
        elif hottest >= NPU_TEMP_WARN_C:
            result.soft.append(
                f"NPU 最高温度 {hottest:.0f}℃ ≥ {NPU_TEMP_WARN_C:.0f}℃，"
                "已进降频区，本轮数字不宜用于下结论"
            )
    else:
        result.unknown.append("npu-smi 解析出器件但无温度读数")

    powers = [d["power_w"] for d in devices if d.get("power_w") is not None]
    if powers:
        result.values["npu_power_max_w"] = max(powers)
    unhealthy = [d["id"] for d in devices if d.get("health") not in (None, "OK")]
    if unhealthy:
        result.hard.append(
            "器件自报不健康："
            + "、".join(
                f"NPU {d['id']}={d.get('health')}"
                for d in devices
                if d["id"] in unhealthy
            )
        )


def parse_npu_smi(text: str) -> list[dict[str, Any]]:
    """解析 ``npu-smi info`` 的表格输出。

    入：``text`` 命令标准输出。出：每个器件一项，含 ``id`` / ``name`` / ``health`` /
    ``power_w`` / ``temp_c``，以及（若该器件的第二行也认得）``chip`` / ``phy_id`` /
    ``bus_id`` / ``hbm_used_mb`` / ``hbm_total_mb`` / ``aicore_pct``。

    **``id`` 是 npu-smi 的 NPU（板卡）号，``phy_id`` 是 runtime 设备号**——
    单 chip 机两者同值；多 chip 机一板两 chip，NPU 号 0-7 而 Phy-ID 0-15，
    按卡号查忙闲的调用方必须认 ``phy_id``（不然查的卡和实际用的卡不是同一批
    硬件）。第二行没有 Phy-ID 列时 ``phy_id`` 缺席，调用方回落 ``id``。

    **解析不出就返回空列表，不猜。** 列数随 CANN 版本有增减，故只锚定前几列并容忍
    行尾多出的内容；真的不认得时由调用方记成"未采到"——猜一个数比不给数更糟。

    ``N/A`` 与 ``-`` 一律转成 None：它们表示该读数本次不可用（``-`` 见于多 chip
    板第二块 chip 的功率——功率是整板读数），与 0 不是一回事。
    """
    devices: list[dict[str, Any]] = []
    for line in text.splitlines():
        head = _DEVICE_HEAD.match(line)
        if head is not None:
            devices.append(
                {
                    "id": int(head.group("id")),
                    "name": head.group("name"),
                    "health": head.group("health"),
                    "power_w": _number(head.group("power")),
                    "temp_c": _number(head.group("temp")),
                }
            )
            continue
        body = _DEVICE_BODY.match(line)
        if body is not None and devices:
            detail: dict[str, Any] = {
                "chip": int(body.group("chip")),
                "bus_id": body.group("bus"),
                "aicore_pct": _number(body.group("aicore")),
                "hbm_used_mb": int(body.group("hbm_used")),
                "hbm_total_mb": int(body.group("hbm_total")),
            }
            if body.group("phy") is not None:
                detail["phy_id"] = int(body.group("phy"))
            devices[-1].update(detail)
    return devices


def _number(raw: str | None) -> float | None:
    """入：``raw`` 原始字段。出：浮点读数；``N/A``／``-``／不可解析时为 None。"""
    if raw is None or raw.upper() == "N/A" or raw == "-":
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def _sample_service(
    service_pid: int | None, baseline_rss_mb: float | None, result: HealthSample
) -> None:
    """推理服务的常驻内存及其相对首次的增长。

    入：``service_pid``、``baseline_rss_mb`` 最早一次读数、``result``。出：无。

    增长判定要有基准：单点读数无法区分"一直这么大"与"涨上来的"，而只有后者会让吞吐
    逐轮下降。没有基准时只记读数，不下判断。
    """
    if service_pid is None:
        result.unknown.append("服务进程号未知，RSS 未采到")
        return
    rss = read_rss_mb(service_pid)
    if rss is None:
        result.unknown.append(
            f"进程 {service_pid} 的 RSS 未采到（可能已退出或平台不支持）"
        )
        return
    result.values["service_rss_mb"] = round(rss, 1)
    result.values["service_pid"] = service_pid
    if baseline_rss_mb is None or baseline_rss_mb <= 0:
        return
    result.values["service_rss_baseline_mb"] = round(baseline_rss_mb, 1)
    ratio = rss / baseline_rss_mb
    result.values["service_rss_growth"] = round(ratio, 2)
    if ratio >= RSS_GROWTH_WARN_RATIO:
        result.soft.append(
            f"服务常驻内存已增至首次的 {ratio:.1f} 倍"
            f"（{baseline_rss_mb:.0f}MB → {rss:.0f}MB），各轮吞吐可能逐轮下降"
        )


def read_rss_mb(pid: int) -> float | None:
    """入：``pid`` 进程号。出：常驻内存 MB；读不到时为 None。

    读 ``/proc/<pid>/status`` 的 ``VmRSS``。Windows 上没有 procfs，故返回 None 并由
    调用方记成"未采到"——**不是 0**。
    """
    try:
        text = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
    except OSError:
        return None
    match = re.search(r"^VmRSS:\s+(\d+)\s+kB", text, re.MULTILINE)
    if match is None:
        return None
    return int(match.group(1)) / 1024


def _run_command(argv: list[str]) -> tuple[int, str, str]:
    """入：``argv`` 命令行。出：``(返回码, stdout, stderr)``。

    只用于只读查询命令。超时按失败处理，由调用方记成"未采到"。
    """
    try:
        completed = subprocess.run(  # noqa: S603 - 固定只读查询命令
            argv,
            capture_output=True,
            text=True,
            timeout=_NPU_SMI_TIMEOUT_SEC,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return 124, "", f"{argv[0]} 超时"
    return completed.returncode, completed.stdout or "", completed.stderr or ""
