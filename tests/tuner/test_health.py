"""环境健康采样与硬阻塞判定的测试（P3 批次 1）。

开工前扫描查出两件事，它们一起决定了这批的范围：

* ``BLOCKED_ENV`` 有产出方也有消费方，**但只在 PREFLIGHT 一处**——运行中途环境劣化
  没有任何通往它的路。
* ``health_warnings`` 到达使用者只有 reconcile 事件与一行摘要，**没有任何门禁消费
  它**；而 ``_sample_health`` 的注释写的目的是"防环境变慢被误判为优化无效"。那个
  目的此前没有达到：告警只是记了一笔，DECIDE 照样判 ``stop_no_gain``。另外
  ``enable_health_sampling`` 协调器从来没传过，故它在生产路径上是死代码。

所以本批不只补采样，还要把硬档接到判定上——否则就是再造一批"写而无人读"的事实。

三组用例：

* **解析与分档**——真实 ``npu-smi info`` 表格、``N/A``、不认得的格式；三档的边界
* **"没采到" ≠ "正常"**——命令缺失、非零返回、格式不认，一律 unknown 且**不阻塞**
* **接到判定上**——硬档每个阶段都拦；软档不拦（声明为批次 2 的输入）
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tuner.phases import model as pm
from tuner.phases.predicates import decide_next_phase
from tuner.state import health
from tuner.state.reconcile import Reconciler
from tuner.state.store import StateStore

# 真实 `npu-smi info` 的表格形态（含 Warning 器件与 N/A 读数）
NPU_SMI_OUT = """\
+------------------------------------------------------------------------------------------------+
| npu-smi 23.0.rc1                 Version: 23.0.rc1                                             |
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 0     910B4               | OK            | 88.6        44                0    / 0             |
| 0                         | 0000:C1:00.0  | 0           0    / 0          3161 / 65536         |
+===========================+===============+====================================================+
| 2     910B4               | OK            | 310.2       61                0    / 0             |
| 0                         | 0000:C2:00.0  | 98          0    / 0          60123 / 65536        |
+===========================+===============+====================================================+
"""


# npu-smi 26.1.1 多 chip 形态（Ascend910 一板两 chip，8 板 16 chip）的真实回显
# 片段——同事机器 11-17 现场取样。与单 chip 形态三处不同，三处都曾致误判：
# 第二行多 Phy-ID 列、同板第二 chip 的 Power 显示 "-"、NPU 号 0-7 而 Phy-ID 0-15。
NPU_SMI_MULTICHIP_OUT = """\
+------------------------------------------------------------------------------------------------------------------+
| npu-smi 26.1.1                              Version: 26.1.1                                                      |
+---------------------------+---------------+----------------------------------------------------------------------+
| NPU   Name                | Health        | Power(W)             Temp(C)                 Hugepages-Usage(page)   |
| Chip  Phy-ID              | Bus-Id        | AICore(%)            Memory-Usage(MB)        HBM-Usage(MB)           |
+===========================+===============+======================================================================+
| 0     Ascend910           | OK            | 218.0                52                      0    / 0                |
| 0     0                   | 0000:9D:00.0  | 46                   0    / 0                33172/ 65536            |
+------------------------------------------------------------------------------------------------------------------+
| 0     Ascend910           | OK            | -                    51                      0    / 0                |
| 1     1                   | 0000:9F:00.0  | 0                    0    / 0                31519/ 65536            |
+===========================+===============+======================================================================+
| 1     Ascend910           | OK            | 210.6                52                      0    / 0                |
| 0     2                   | 0000:99:00.0  | 49                   0    / 0                19041/ 65536            |
+------------------------------------------------------------------------------------------------------------------+
| 1     Ascend910           | OK            | -                    51                      0    / 0                |
| 1     3                   | 0000:9B:00.0  | 0                    0    / 0                3360 / 65536            |
+===========================+===============+======================================================================+
| 2     Ascend910           | OK            | 167.8                51                      0    / 0                |
| 0     4                   | 0000:95:00.0  | 0                    0    / 0                3659 / 65536            |
+------------------------------------------------------------------------------------------------------------------+
| 2     Ascend910           | OK            | -                    49                      0    / 0                |
| 1     5                   | 0000:97:00.0  | 0                    0    / 0                3312 / 65536            |
+===========================+===============+======================================================================+
| 3     Ascend910           | OK            | 171.6                49                      0    / 0                |
| 0     6                   | 0000:91:00.0  | 0                    0    / 0                3660 / 65536            |
+------------------------------------------------------------------------------------------------------------------+
| 3     Ascend910           | OK            | -                    49                      0    / 0                |
| 1     7                   | 0000:93:00.0  | 0                    0    / 0                3339 / 65536            |
+===========================+===============+======================================================================+
| 4     Ascend910           | OK            | 169.8                49                      0    / 0                |
| 0     8                   | 0000:8D:00.0  | 0                    0    / 0                3130 / 65536            |
+------------------------------------------------------------------------------------------------------------------+
| 4     Ascend910           | OK            | -                    51                      0    / 0                |
| 1     9                   | 0000:8F:00.0  | 0                    0    / 0                2878 / 65536            |
+===========================+===============+======================================================================+
| 5     Ascend910           | OK            | 166.6                51                      0    / 0                |
| 0     10                  | 0000:89:00.0  | 0                    0    / 0                3131 / 65536            |
+------------------------------------------------------------------------------------------------------------------+
| 5     Ascend910           | OK            | -                    51                      0    / 0                |
| 1     11                  | 0000:8B:00.0  | 0                    0    / 0                2879 / 65536            |
+===========================+===============+======================================================================+
| 6     Ascend910           | OK            | 171.3                49                      0    / 0                |
| 0     12                  | 0000:85:00.0  | 0                    0    / 0                3130 / 65536            |
+------------------------------------------------------------------------------------------------------------------+
| 6     Ascend910           | OK            | -                    50                      0    / 0                |
| 1     13                  | 0000:87:00.0  | 0                    0    / 0                2877 / 65536            |
+===========================+===============+======================================================================+
| 7     Ascend910           | OK            | 167.4                49                      0    / 0                |
| 0     14                  | 0000:81:00.0  | 0                    0    / 0                3119 / 65536            |
+------------------------------------------------------------------------------------------------------------------+
| 7     Ascend910           | OK            | -                    49                      0    / 0                |
| 1     15                  | 0000:83:00.0  | 0                    0    / 0                2889 / 65536            |
+===========================+===============+======================================================================+
+---------------------------+---------------+----------------------------------------------------------------------+
| NPU     Chip              | Process id    | Process name       | Process memory(MB)    | Process id in container |
+===========================+===============+======================================================================+
| 0       0                 | 162052        | msmodelslim        | 117                   | 2693732                 |
| 0       0                 | 162054        | msmodelslim        | 29674                 | 2693734                 |
| 0       1                 | 162052        | msmodelslim        | 28692                 | 2693732                 |
+===========================+===============+======================================================================+
| 1       0                 | 162075        | msmodelslim        | 15983                 | 2693752                 |
| 1       1                 | 162072        | msmodelslim        | 536                   | 2693749                 |
+===========================+===============+======================================================================+
| 2       0                 | 162067        | msmodelslim        | 592                   | 2693744                 |
| 2       1                 | 162053        | msmodelslim        | 501                   | 2693733                 |
+===========================+===============+======================================================================+
| 3       0                 | 162076        | msmodelslim        | 592                   | 2693753                 |
| 3       1                 | 162055        | msmodelslim        | 528                   | 2693735                 |
+===========================+===============+======================================================================+
| No running processes found in NPU 4                                                                              |
+===========================+===============+======================================================================+
| No running processes found in NPU 5                                                                              |
+===========================+===============+======================================================================+
| No running processes found in NPU 6                                                                              |
+===========================+===============+======================================================================+
| No running processes found in NPU 7                                                                              |
+===========================+===============+======================================================================+
"""

# 115 单 chip 老版真回显（npu-smi 25.5.0、Ascend910B3、8 卡，每卡 Chip=0），
# 11-17 验证窗现场取样。与上面那份 NPU_SMI_OUT 的分工：这份是**真机原样**
# （解析面的证据），那份是为健康分档构造的合成夹具（温度/HBM 刻意踩阈值）。
# 两版形态差异（都要能解析）：
#   * 单 chip 第二行只有 Chip 号、后面紧跟 Bus-Id（多 chip 版多一列 Phy-ID）；
#   * 功率逐卡都有真值（多 chip 版同板第二块显示 `-`）；
#   * 进程段这里是 4 列（多 chip 版 5 列，多「Process id in container」）——
#     两种列数都不得被当成器件行。
NPU_SMI_SINGLECHIP_REAL = """\
+------------------------------------------------------------------------------------------------+
| npu-smi 25.5.0                   Version: 25.5.0                                               |
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 0     910B3               | OK            | 87.7        35                0    / 0             |
| 0                         | 0000:C1:00.0  | 0           0    / 0          60917/ 65536         |
+===========================+===============+====================================================+
| 1     910B3               | OK            | 92.9        36                0    / 0             |
| 0                         | 0000:01:00.0  | 0           0    / 0          3461 / 65536         |
+===========================+===============+====================================================+
| 2     910B3               | OK            | 88.9        35                0    / 0             |
| 0                         | 0000:C2:00.0  | 0           0    / 0          3461 / 65536         |
+===========================+===============+====================================================+
| 3     910B3               | OK            | 91.8        36                0    / 0             |
| 0                         | 0000:02:00.0  | 0           0    / 0          3454 / 65536         |
+===========================+===============+====================================================+
| 4     910B3               | OK            | 94.3        34                0    / 0             |
| 0                         | 0000:81:00.0  | 0           0    / 0          55531/ 65536         |
+===========================+===============+====================================================+
| 5     910B3               | OK            | 89.8        36                0    / 0             |
| 0                         | 0000:41:00.0  | 0           0    / 0          55521/ 65536         |
+===========================+===============+====================================================+
| 6     910B3               | OK            | 91.7        35                0    / 0             |
| 0                         | 0000:82:00.0  | 0           0    / 0          55443/ 65536         |
+===========================+===============+====================================================+
| 7     910B3               | OK            | 90.5        35                0    / 0             |
| 0                         | 0000:42:00.0  | 0           0    / 0          55434/ 65536         |
+===========================+===============+====================================================+
+---------------------------+---------------+----------------------------------------------------+
| NPU     Chip              | Process id    | Process name             | Process memory(MB)      |
+===========================+===============+====================================================+
| 0       0                 | 3500735       | VLLMEngineCor            | 57466                   |
+===========================+===============+====================================================+
| No running processes found in NPU 1                                                            |
+===========================+===============+====================================================+
| No running processes found in NPU 2                                                            |
+===========================+===============+====================================================+
| No running processes found in NPU 3                                                            |
+===========================+===============+====================================================+
| 4       0                 | 1219314       | VLLMWorker_TP            | 52090                   |
+===========================+===============+====================================================+
| 5       0                 | 1219315       | VLLMWorker_TP            | 52143                   |
+===========================+===============+====================================================+
| 6       0                 | 2574101       | VLLMWorker_TP            | 52065                   |
+===========================+===============+====================================================+
| 7       0                 | 2574102       | VLLMWorker_TP            | 52057                   |
+===========================+===============+====================================================+
"""


def runner_for(out: str, code: int = 0, err: str = ""):
    """出：返回给定输出的假命令执行器。"""
    return lambda argv: (code, out, err)


@pytest.fixture
def present(monkeypatch):
    """把 ``npu-smi`` 伪装成在 PATH 上——本机没有它，而要测的是采到之后的分档。"""
    monkeypatch.setattr(health.shutil, "which", lambda name: f"/usr/bin/{name}")


# ------------------------------------------------- 解析


def test_parses_a_real_npu_smi_table():
    """解析真实表格：每个器件两行，取号、名、健康、功率、温度与 HBM。"""
    devices = health.parse_npu_smi(NPU_SMI_OUT)
    assert [d["id"] for d in devices] == [0, 2]
    assert devices[0]["temp_c"] == 44.0 and devices[0]["power_w"] == 88.6
    assert devices[1]["hbm_used_mb"] == 60123 and devices[1]["hbm_total_mb"] == 65536
    assert devices[1]["aicore_pct"] == 98.0


def test_multichip_table_is_not_mistaken_for_unhealthy_devices():
    """多 chip 形态不得把 Bus-Id 读成 Health（真机 INIT 误判 BLOCKED_ENV 的根因）。

    旧式正则的 name/health 两格都是 ``\S+``，于是第二行
    ``| 0  0 | 0000:9D:00.0 | …`` 被当成"另一个器件"：Phy-ID 进 name、
    **Bus-Id 进 health**——每块 chip 伪装成一个自报不健康的器件，报文列出
    一串 ``NPU 1=0000:9F:00.0`` 式的"健康值"，环境硬阻塞当场成立。
    """
    devices = health.parse_npu_smi(NPU_SMI_MULTICHIP_OUT)
    # 没有任何器件的 health 是 Bus-Id 形态
    assert all(":" not in d["health"] for d in devices)
    assert {d["health"] for d in devices} == {"OK"}
    assert {d["name"] for d in devices} == {"Ascend910"}
    # 器件名也不是 Phy-ID 数字（注：挡法在 health 格——器件名本身可以数字
    # 开头，115 的 ``910B4`` 即是，拿 name 格做判据会把真器件行挡掉）
    assert all(not d["name"].isdigit() for d in devices)
    # 八板各两 chip＝十六个器件（旧式：一半真行被 "-" 功率挡掉、十六个伪行
    # 混入——伪行的 health 就是那串 Bus-Id，真机报文照此列出）
    assert len(devices) == 16
    assert [d["id"] for d in devices] == [0, 0, 1, 1, 2, 2, 3, 3,
                                          4, 4, 5, 5, 6, 6, 7, 7]
    assert [d["chip"] for d in devices] == [0, 1] * 8
    assert [d["phy_id"] for d in devices] == list(range(16))


def test_dash_power_on_the_second_chip_is_none_not_a_dropped_row():
    """同板第二 chip 的 Power 显示 ``-``（功率是整板读数）——容它，否则这半
    数真器件行整行匹配失败被丢，HBM 与健康状态一起消失。"""
    devices = health.parse_npu_smi(NPU_SMI_MULTICHIP_OUT)
    seconds = [d for d in devices if d["chip"] == 1]
    assert len(seconds) == 8
    assert all(d["power_w"] is None for d in seconds)
    # 被丢的话这些读数就没了
    assert [d["hbm_used_mb"] for d in seconds] == [
        31519, 3360, 3312, 3339, 2878, 2879, 2877, 2889
    ]
    assert all(d["temp_c"] is not None for d in seconds)
    # 首 chip 的功率读得到（整板读数挂在第一块上）
    firsts = [d for d in devices if d["chip"] == 0]
    assert all(isinstance(d["power_w"], float) for d in firsts)


def test_multichip_hbm_lands_on_the_right_chip():
    """第二行的 Phy-ID 列不得把 HBM/AICore 整族挡掉（BODY 旧式要求 chip 号后
    紧跟竖线，多一列就匹配不上，表现是"采不到"）。"""
    devices = health.parse_npu_smi(NPU_SMI_MULTICHIP_OUT)
    assert [d["hbm_used_mb"] for d in devices] == [
        33172, 31519, 19041, 3360, 3659, 3312, 3660, 3339,
        3130, 2878, 3131, 2879, 3130, 2877, 3119, 2889,
    ]
    assert devices[0]["bus_id"] == "0000:9D:00.0"
    assert devices[0]["aicore_pct"] == 46.0
    assert devices[-1]["bus_id"] == "0000:83:00.0"


def test_process_section_is_not_mistaken_for_devices():
    """回显尾部的进程段不得混进器件表（完整回显才验得到的面）。

    进程段的行形如 ``| 0  0 | 162052 | msmodelslim | …``：第一格是 NPU 号、
    第二格是 **Process id**（纯数字）——health 格锚字母开头/N\u002fA 把它挡在外面。
    另有 ``| No running processes found in NPU 4 |`` 这类整行文字，第一格
    非数字、同样不匹配。片段夹具（只截器件表）验不到这两类行，而真机回显
    一定带着它们。
    """
    text = NPU_SMI_MULTICHIP_OUT
    assert "msmodelslim" in text and "No running processes found" in text
    devices = health.parse_npu_smi(text)
    # 器件数＝8 板×2 chip；进程段若混入会多出十余项
    assert len(devices) == 16
    # 进程名/进程号都没能挤进任何一格
    assert all(d["name"] == "Ascend910" for d in devices)
    assert all(d["health"] == "OK" for d in devices)


def test_parses_the_real_single_chip_table_including_its_process_section():
    """115 老版真回显（25.5.0 单 chip 8 卡）：八个器件齐、读数逐项对数。

    与多 chip 腿成对——两版形态都要能解析，且两版的进程段（这版 4 列、
    26.1.1 版 5 列）都不得被当成器件行：进程段第二格是 Process id（纯数字），
    health 格锚「字母开头或 N/A」把它挡在外面；``No running processes found
    in NPU X`` 这类整行文字第一格非数字、同样不匹配。
    """
    devices = health.parse_npu_smi(NPU_SMI_SINGLECHIP_REAL)
    assert len(devices) == 8
    assert [d["id"] for d in devices] == list(range(8))
    assert {d["name"] for d in devices} == {"910B3"}
    assert {d["health"] for d in devices} == {"OK"}
    # 单 chip：每卡 Chip=0，且没有 Phy-ID 列（卡号即 runtime 设备号）
    assert {d["chip"] for d in devices} == {0}
    assert all("phy_id" not in d for d in devices)
    # 逐卡读数（功率这版逐卡都有真值）
    assert [d["power_w"] for d in devices] == [
        87.7, 92.9, 88.9, 91.8, 94.3, 89.8, 91.7, 90.5
    ]
    assert [d["temp_c"] for d in devices] == [
        35.0, 36.0, 35.0, 36.0, 34.0, 36.0, 35.0, 35.0
    ]
    assert [d["hbm_used_mb"] for d in devices] == [
        60917, 3461, 3461, 3454, 55531, 55521, 55443, 55434
    ]
    assert devices[0]["bus_id"] == "0000:C1:00.0"
    # 进程段真的在夹具里（含 4 列形与整行文字两类），却没混进器件表
    assert "VLLMEngineCor" in NPU_SMI_SINGLECHIP_REAL
    assert "No running processes found" in NPU_SMI_SINGLECHIP_REAL


def test_both_npu_smi_generations_parse_with_one_parser():
    """一份解析器同时认两代回显——解析器全仓只有一份，三面（健康查/卡忙闸/
    PREFLIGHT 探针）复用它，任一代认不出就是那一代机器上三面同时瞎。"""
    old = health.parse_npu_smi(NPU_SMI_SINGLECHIP_REAL)
    new = health.parse_npu_smi(NPU_SMI_MULTICHIP_OUT)
    assert len(old) == 8 and len(new) == 16
    for devices in (old, new):
        assert all(d["health"] == "OK" for d in devices)
        assert all(isinstance(d["hbm_used_mb"], int) for d in devices)
        assert all(":" not in d["health"] for d in devices)


def test_na_becomes_none_not_zero():
    """``N/A`` 转 None 而非 0——它表示本次读不到，与"功率为零"不是一回事。

    转成 0 会让"读不到温度"变成"温度 0℃"，而后者看起来完全正常。
    """
    text = NPU_SMI_OUT.replace(
        "| 0     910B4               | OK            | 88.6        44",
        "| 0     910B4               | OK            | N/A         N/A",
    )
    devices = health.parse_npu_smi(text)
    assert devices[0]["power_w"] is None and devices[0]["temp_c"] is None


def test_unparseable_output_yields_no_devices():
    """格式不认得就返回空，不猜——猜一个数比不给数更糟。"""
    assert health.parse_npu_smi("npu-smi: command reorganized\nnothing here") == []


def test_extra_columns_do_not_break_parsing():
    """列数随 CANN 版本有增减，行尾多出的内容不应让解析失败。"""
    text = NPU_SMI_OUT.replace("0    / 0             |", "0    / 0   | extra |")
    assert len(health.parse_npu_smi(text)) == 2


# ------------------------------------------------- 分档


def test_hot_device_is_soft_not_hard(tmp_path, present):
    """温度进降频区记软档：数字还能出，但不该用来下结论。"""
    hot = NPU_SMI_OUT.replace("61 ", "93 ")
    result = health.sample(tmp_path, runner=runner_for(hot))
    assert result.hard == []
    assert any("降频区" in w for w in result.soft), result.soft


def test_overheated_device_is_hard(tmp_path, present):
    """温度超硬上限记硬档——再测也测不出可用的数字。"""
    boiling = NPU_SMI_OUT.replace("61 ", "104")
    result = health.sample(tmp_path, runner=runner_for(boiling))
    assert any("≥" in w for w in result.hard), result.hard


def test_device_self_reported_unhealthy_is_hard(tmp_path, present):
    """器件自报不健康记硬档——这是最直接的一手信号。"""
    broken = NPU_SMI_OUT.replace("| OK            | 310.2", "| Alarm         | 310.2")
    result = health.sample(tmp_path, runner=runner_for(broken))
    assert any("自报不健康" in w for w in result.hard), result.hard


def test_healthy_device_produces_no_warning(tmp_path, present):
    """正常读数不报任何告警——钉住上面几条不是靠"一律报"实现的。"""
    result = health.sample(tmp_path, runner=runner_for(NPU_SMI_OUT))
    assert result.hard == [] and result.soft == []
    assert result.values["npu_temp_max_c"] == 61.0


def test_worst_device_is_reported_not_the_average(tmp_path, present):
    """报最差的那个器件，不报平均。

    平均会把一张降频的卡摊薄到看不出，而复测只要有一张卡降频数字就不可比了。
    """
    mixed = NPU_SMI_OUT.replace("61 ", "95 ")
    result = health.sample(tmp_path, runner=runner_for(mixed))
    assert result.values["npu_temp_max_c"] == 95.0
    assert result.soft, "有一张卡进了降频区却没报"


def test_disk_thresholds_have_three_outcomes(tmp_path, present, monkeypatch):
    """磁盘水位三档：硬阻塞 / 软告警 / 无话可说。"""

    class _Usage:
        def __init__(self, free_gb):
            self.free = int(free_gb * 1024**3)
            self.total = self.used = 0

    def usage_of(free_gb):
        monkeypatch.setattr(health.shutil, "disk_usage", lambda _p: _Usage(free_gb))
        return health.sample(tmp_path, runner=runner_for(NPU_SMI_OUT))

    assert usage_of(1.0).hard, "磁盘将满未判硬阻塞"
    assert usage_of(10.0).soft and not usage_of(10.0).hard
    assert not usage_of(500.0).soft and not usage_of(500.0).hard


# ------------------------------------------------- "没采到" ≠ "正常"


def test_missing_npu_smi_is_unknown_not_healthy(tmp_path, monkeypatch):
    """命令不在 PATH 上记 unknown，不记告警、也不判健康。

    采样失败静默算作健康，会让它在最该提醒的时候（环境异常常伴随工具异常）恰好
    什么都不说。
    """
    monkeypatch.setattr(health.shutil, "which", lambda name: None)
    result = health.sample(tmp_path)
    assert any("PATH" in u for u in result.unknown)
    assert result.hard == [] and result.soft == []


def test_nonzero_exit_is_unknown(tmp_path, present):
    """命令返回非零记 unknown——它没给出读数，不等于读数正常。"""
    result = health.sample(tmp_path, runner=runner_for("", code=1, err="no device"))
    assert any("返回 1" in u for u in result.unknown), result.unknown
    assert result.hard == []


def test_zero_exit_but_unparseable_is_unknown(tmp_path, present):
    """**返回 0 而格式不认得，也必须记 unknown。**

    这正是"采不到伪装成正常"的入口：命令成功、解析为空，若不吭声就等于宣布环境健康。
    换一个 CANN 版本就可能走到这条路上。
    """
    result = health.sample(tmp_path, runner=runner_for("brand new format\n"))
    assert any("未能解析" in u for u in result.unknown), result.unknown
    assert result.hard == [] and result.soft == []


def test_unknown_is_not_counted_as_a_warning(tmp_path, present):
    """``warnings`` 只含硬档与软档，unknown 单列——否则真告警会被噪声淹没。"""
    result = health.sample(tmp_path, runner=runner_for("unparseable"))
    assert result.unknown and result.warnings == []


def test_missing_service_pid_is_unknown(tmp_path, present):
    """服务进程号未知时 RSS 记 unknown，而不是记 0。"""
    result = health.sample(tmp_path, runner=runner_for(NPU_SMI_OUT))
    assert any("RSS" in u for u in result.unknown)
    assert "service_rss_mb" not in result.values


# ------------------------------------------------- 服务内存增长


def test_rss_growth_warns_against_the_first_sample(tmp_path, present, monkeypatch):
    """相对**最早**一次的增长超阈值记软档。"""
    monkeypatch.setattr(health, "read_rss_mb", lambda pid: 9000.0)
    result = health.sample(
        tmp_path,
        service_pid=4321,
        baseline_rss_mb=4000.0,
        runner=runner_for(NPU_SMI_OUT),
    )
    assert any("倍" in w for w in result.soft), result.soft
    assert result.values["service_rss_growth"] == 2.25


def test_rss_without_a_baseline_records_but_does_not_judge(
    tmp_path, present, monkeypatch
):
    """没有基准时只记读数，不下判断。

    单点读数区分不出"一直这么大"与"涨上来的"，而只有后者会让吞吐逐轮下降。
    """
    monkeypatch.setattr(health, "read_rss_mb", lambda pid: 9000.0)
    result = health.sample(tmp_path, service_pid=4321, runner=runner_for(NPU_SMI_OUT))
    assert result.values["service_rss_mb"] == 9000.0
    assert result.soft == [] and "service_rss_growth" not in result.values


# ------------------------------------------------- 落盘与上报


def reconciler_for(tmp_path: Path, out: str = NPU_SMI_OUT, **kwargs):
    """出：``(run_dir, store, reconciler)``。"""
    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    store = StateStore(run_dir, "tuner-demo")
    store.create_run(model="demo")
    return (
        run_dir,
        store,
        Reconciler(run_dir, store, command_runner=runner_for(out), **kwargs),
    )


def test_snapshot_is_persisted(tmp_path, present):
    """采样落 ``state/health.json``。

    **必须落盘，不能只进事件**：阶段判定是纯函数不做 IO，而采样一个 tick 一次、
    判定一个 tick 若干次，两者只能经产物相接。落盘也让这条判定可离线复算。
    """
    run_dir, store, reconciler = reconciler_for(tmp_path)
    try:
        reconciler.run()
        data = json.loads(
            (run_dir / health.HEALTH_REL_PATH).read_text(encoding="utf-8")
        )
        assert data["latest"]["values"]["npu_temp_max_c"] == 61.0
        assert len(data["samples"]) == 1
    finally:
        store.close()


def test_history_accumulates_and_is_capped(tmp_path, present):
    """历史累积但有上限——保留历史才能算"相对首次"的增长。"""
    run_dir, store, reconciler = reconciler_for(tmp_path)
    try:
        for _ in range(health.HEALTH_HISTORY_MAX + 5):
            reconciler.run()
        data = json.loads(
            (run_dir / health.HEALTH_REL_PATH).read_text(encoding="utf-8")
        )
        assert len(data["samples"]) == health.HEALTH_HISTORY_MAX
    finally:
        store.close()


def test_baseline_rss_takes_the_earliest_sample(tmp_path):
    """基准取最早一次而非上一次。

    相邻两次的差被噪声淹没，而"相对起点涨了多少"才是内存膨胀的信号。
    """
    history = [
        {"values": {}},
        {"values": {"service_rss_mb": 4000.0}},
        {"values": {"service_rss_mb": 7000.0}},
    ]
    assert Reconciler._baseline_rss(history) == 4000.0  # noqa: SLF001


def test_unknown_alone_does_not_make_the_report_acted(tmp_path, monkeypatch):
    """只有"没采到"时不算有动作——否则每个 tick 都会写一条同样的事件。

    环境没变的话"未采到"是恒定的，计入会让事件流全是噪声，而真告警混在里面看不见。
    """
    monkeypatch.setattr(health.shutil, "which", lambda name: None)
    run_dir, store, reconciler = reconciler_for(tmp_path)
    try:
        report = reconciler.run()
        assert report.health_unknown and report.health_warnings == []
        assert report.acted is False
    finally:
        store.close()


def test_warning_makes_the_report_acted_and_summarised(tmp_path, present):
    """有告警时算有动作，且摘要里能看到条数。"""
    run_dir, store, reconciler = reconciler_for(
        tmp_path, out=NPU_SMI_OUT.replace("61 ", "104")
    )
    try:
        report = reconciler.run()
        assert report.acted and "环境告警" in report.summary()
        assert "health_unknown" in report.as_payload()
    finally:
        store.close()


def test_snapshot_write_failure_is_reported_not_raised(tmp_path, present, monkeypatch):
    """快照写不下去只记进 failures，不抛。

    采样是诊断，它写不下去不该中断 tick——而且写不下去本身往往正是磁盘告警要说的
    那件事，这时更不能让它把整个 tick 带崩。
    """
    import tuner.state.reconcile as rc

    run_dir, store, reconciler = reconciler_for(tmp_path)

    def boom(*args, **kwargs):
        raise OSError("no space left on device")

    monkeypatch.setattr(rc, "atomic_write_json", boom)
    try:
        report = reconciler.run()
        assert any("健康快照落盘失败" in f for f in report.failures)
    finally:
        store.close()


def test_sampling_is_on_by_default(tmp_path, present):
    """采样默认开启。

    它此前默认关闭且协调器从未传过这个开关，故 ``_sample_health`` 在生产路径上一次
    都没跑过——而它要防的事恰恰只在生产路径上才会发生。
    """
    run_dir, store, reconciler = reconciler_for(tmp_path)
    try:
        assert reconciler.enable_health_sampling is True
        reconciler.run()
        assert (run_dir / health.HEALTH_REL_PATH).is_file()
    finally:
        store.close()


# ------------------------------------------------- 接到判定上


def blocking_inputs(phase: str = pm.BASELINE) -> dict:
    """出：带环境硬阻塞事实的冻结输入。"""
    return {"phase": phase, "env_blocking": ("磁盘可用空间 1.0GB < 5.0GB",)}


def test_hard_condition_blocks_every_phase():
    """硬档在每个阶段都拦。

    此前 ``BLOCKED_ENV`` 只在 PREFLIGHT 一处产出，运行中途劣化没有通往它的路。
    """
    for phase in (
        pm.PREFLIGHT,
        pm.BASELINE,
        pm.PROFILE,
        pm.E_PRIME_REPROFILE,
        pm.DOMAIN_SERVING,
        pm.DOMAIN_QUANT,
        pm.DOMAIN_HYPERPARAM,
    ):
        decision = decide_next_phase(blocking_inputs(phase))
        assert decision is not None and decision.blocked_reason == "BLOCKED_ENV", (
            f"{phase} 没有拦住环境硬阻塞"
        )


def test_block_detail_names_the_condition():
    """阻塞说明要指出是哪一条——"环境不行"无法处置。"""
    decision = decide_next_phase(blocking_inputs())
    assert decision is not None and "磁盘可用空间" in decision.detail


def test_soft_conditions_do_not_block(tmp_path, present):
    """软档不拦——它归批次 2 的可比性判定。

    **这是"声明为诊断专用"而非"算出了诊断又扔掉"**：软档说的是"这次数字不该用来
    下结论"，那条路要先有环境快照可比才能走。

    经真实链路断言（采样 → 落盘 → ``_env_blocking`` 读出），而不是手搭一个
    ``env_soft`` 键——那个键不存在，手搭会写出一条看着通过其实什么都没验的用例。
    """
    from tuner.coordinator import Coordinator
    from tuner.executors.base import ExecutorDeps

    run_dir, store, reconciler = reconciler_for(
        tmp_path, out=NPU_SMI_OUT.replace("61 ", "93 ")
    )
    report = reconciler.run()
    store.close()
    assert report.health_warnings, "降频区没有记软告警"

    coordinator = Coordinator(
        run_dir,
        "tuner-demo",
        params={"intent": {"mode": "full_loop"}},
        deps=ExecutorDeps(run_dir=run_dir, http_post=lambda url, timeout: 200),
    )
    try:
        assert coordinator._env_blocking() == (), "软档被当成硬阻塞了"  # noqa: SLF001
    finally:
        coordinator.close()


def test_unknown_readings_do_not_block():
    """**"没采到"不得阻塞。**

    本机就是这种情形（没有 npu-smi、没有 procfs）。把"读不到"当成"不健康"会让控制面
    在任何非昇腾机器上一步都走不动。
    """
    assert decide_next_phase({"phase": pm.BASELINE, "env_blocking": ()}) is None


def test_many_conditions_are_capped_but_counted():
    """条件很多时说明截断，但要报出总数。"""
    many = tuple(f"条件 {i}" for i in range(20))
    decision = decide_next_phase({"phase": pm.BASELINE, "env_blocking": many})
    assert decision is not None and "另有" in decision.detail


def test_coordinator_reads_the_snapshot_through_the_real_path(tmp_path):
    """协调器的 ``_env_blocking`` 真的从快照里读。

    手搭 ``env_blocking`` 会把"采样落盘 → 冻结读出"这条链路绕过去——那正是上一轮
    栽在工具目录上的那类夹具不保真：构造正确不等于被正确取用。
    """
    from tuner.coordinator import Coordinator
    from tuner.executors.base import ExecutorDeps

    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    store = StateStore(run_dir, "tuner-demo")
    store.create_run(model="demo")
    store.close()
    (run_dir / health.HEALTH_REL_PATH).write_text(
        json.dumps({"latest": {"hard": ["磁盘可用空间 1.0GB < 5.0GB"], "soft": []}}),
        encoding="utf-8",
    )
    coordinator = Coordinator(
        run_dir,
        "tuner-demo",
        params={"intent": {"mode": "full_loop"}},
        deps=ExecutorDeps(run_dir=run_dir, http_post=lambda url, timeout: 200),
    )
    try:
        assert coordinator._env_blocking() == (  # noqa: SLF001
            "磁盘可用空间 1.0GB < 5.0GB",
        )
    finally:
        coordinator.close()


def test_missing_snapshot_means_no_blocking(tmp_path):
    """没有快照时不拦——首个 tick 的冻结发生在校准之后，但 resume 等路径不保证。"""
    from tuner.coordinator import Coordinator
    from tuner.executors.base import ExecutorDeps

    run_dir = tmp_path / "tuner-demo"
    (run_dir / "state").mkdir(parents=True)
    store = StateStore(run_dir, "tuner-demo")
    store.create_run(model="demo")
    store.close()
    coordinator = Coordinator(
        run_dir,
        "tuner-demo",
        params={"intent": {"mode": "full_loop"}},
        deps=ExecutorDeps(run_dir=run_dir, http_post=lambda url, timeout: 200),
    )
    try:
        assert coordinator._env_blocking() == ()  # noqa: SLF001
    finally:
        coordinator.close()
