"""刀A 耐久探针的契约测试（v7 S1-8）。

钉四件事：

1. **单一入口的形状**：``run_probe`` 一次探齐卡＋端口、结构化 JSON、
   probed_at 可解析——S2a 接线窗只消费形状，形状先冻住。
2. **fail-soft 枚举**：探针的每个失败面（不在 PATH／执行异常／退出码
   非零／解析不出器件／单口绑定异常）都落结构化 reason/error，**探针
   永不抛**——探针是「世界怎么样」的取数面，它自己失败只说明「没探到」。
3. **单源纪律**：卡面解析复用 ``state.health.parse_npu_smi``（喂同一份
   910B4 表格，器件数与 health 字段逐项对上——两份解析器才会漂）。
4. **库模块纪律**：不进 ``_MODULES``、无 action 注册——五查是世界重推导
   不是 agent 行动，S1 生产不可见（S2a 接线窗才挂）。
"""

from __future__ import annotations

import socket
from datetime import datetime

import pytest

from msagent.tuner_orchestrator.executors import _MODULES, probe
from msagent.tuner_orchestrator.executors.env import _port_available
from msagent.tuner_orchestrator.state.health import parse_npu_smi

# 真实 `npu-smi info` 的表格形态（与 test_health.py 的 NPU_SMI_OUT 同源格式：
# 每器件两行、管道分列；含一个 Warning 器件——自报坏是「探到的坏」要原样过）
NPU_SMI_TEXT = """\
+------------------------------------------------------------------------------------------------+
| npu-smi 23.0.rc1                 Version: 23.0.rc1                                             |
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 0     910B4               | OK            | 92.5        42                0    / 0             |
| 0                         | 0000:C1:00.0  | 0           0    / 0          3161 / 65536         |
+===========================+===============+====================================================+
| 1     910B4               | OK            | 94.1        43                0    / 0             |
| 0                         | 0000:C2:00.0  | 0           0    / 0          3200 / 65536         |
+===========================+===============+====================================================+
| 2     910B4               | Warning       | 101.0       51                0    / 0             |
| 0                         | 0000:C3:00.0  | 0           0    / 0          60123 / 65536        |
+---------------------------+---------------+----------------------------------------------------+
"""


def _ok_runner(argv):
    """出：固定回真表格的假 runner（单测注入面）。"""
    assert argv == ["npu-smi", "info"]
    return 0, NPU_SMI_TEXT, ""


@pytest.fixture
def smi_on_path(monkeypatch):
    """把 npu-smi 钉在 PATH 上（开发机是 Windows、盒上无 npu-smi——探针的
    PATH 守卫在真机之外的平台会拦在注入 runner 之前，两平台测试同形态）。"""
    monkeypatch.setattr(probe.shutil, "which", lambda name: "/fake/bin/npu-smi")


# ---------------------------------------------------------------- 卡面单源


def test_cards_probe_reuses_the_health_parser(smi_on_path):
    """单源纪律：probe 喂同一份表格，器件数与解析字段与 health.parse_npu_smi
    逐项一致——probe 若另抄一份解析器，列数随 CANN 漂移时只会修一面。"""
    cards = probe.probe_cards(runner=_ok_runner)
    assert cards["available"] is True
    assert cards["count"] == 3
    reference = parse_npu_smi(NPU_SMI_TEXT)
    assert cards["devices"] == reference
    # 器件自报 health 不好（Warning）是「探到的坏」原样在场，不影响 available
    assert cards["devices"][2]["health"] == "Warning"


# ------------------------------------------------------------ fail-soft 枚举


def test_cards_probe_reports_missing_from_path(monkeypatch):
    """失败面①：npu-smi 不在 PATH——结构化 reason，不抛。"""
    monkeypatch.setattr(probe.shutil, "which", lambda name: None)
    cards = probe.probe_cards(runner=_ok_runner)
    assert cards["available"] is False
    assert "PATH" in cards["reason"]
    assert cards["devices"] == [] and cards["count"] == 0


def test_cards_probe_reports_runner_exception(smi_on_path):
    """失败面②：执行异常——异常名进 reason，不抛（探针自身故障≠世界故障）。"""

    def boom(argv):
        raise OSError("fork: retry")

    cards = probe.probe_cards(runner=boom)
    assert cards["available"] is False
    assert "OSError" in cards["reason"]
    assert "fork" in cards["reason"]


def test_cards_probe_reports_nonzero_exit(smi_on_path):
    """失败面③：退出码非零——返回码与输出尾进 reason（msprof 族教训：退出码
    不可信的面在 npu-smi 上同样按「未探到」处理，不猜）。"""

    def bad(argv):
        return 3, "", "driver not ready"

    cards = probe.probe_cards(runner=bad)
    assert cards["available"] is False
    assert "3" in cards["reason"]
    assert "driver not ready" in cards["reason"]


def test_cards_probe_reports_unparseable_output(smi_on_path):
    """失败面④：输出解析不出器件行（parse_npu_smi 返回空＝不猜）——
    available=False 而非空表假成功。"""

    def garbage(argv):
        return 0, "hello world\nnothing here", ""

    cards = probe.probe_cards(runner=garbage)
    assert cards["available"] is False
    assert "解析" in cards["reason"]


# ------------------------------------------------------------------ 端口面


def _free_port() -> int:
    """出：本机一个当前空闲的端口号（OS 分配）。"""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_port_bind_available_mirrors_the_env_judgement():
    """端口面镜像 env._port_available 的实际绑定判据：同一口两函数同判
    （S2a 收编前的并存期锁住行为等价）；非正端口号直接 False。"""
    port = _free_port()
    assert probe.port_bind_available(port) is True
    assert probe.port_bind_available(port) == _port_available(port)

    with socket.socket() as holder:
        holder.bind(("127.0.0.1", port))
        holder.listen(1)
        assert probe.port_bind_available(port) is False
        assert probe.port_bind_available(port) == _port_available(port)

    assert probe.port_bind_available(0) is False
    assert probe.port_bind_available(-1) is False


# --------------------------------------------------------------- 单一入口


def test_run_probe_shapes_the_whole_picture(smi_on_path):
    """单一入口形状：一次探齐卡＋端口、probed_at 可解析、ports 按入参
    顺序逐口记录——S2a 接线窗只消费形状，形状在本钉冻住。"""
    free = _free_port()
    taken = _free_port()
    holder = socket.socket()
    holder.bind(("127.0.0.1", taken))
    holder.listen(1)
    try:
        report = probe.run_probe([free, taken, free], runner=_ok_runner)
    finally:
        holder.close()

    # probed_at 是 ISO 时刻（全仓账本同一形态）
    datetime.fromisoformat(report["probed_at"])
    assert set(report) == {"probed_at", "cards", "ports"}

    assert report["cards"]["available"] is True
    assert report["cards"]["count"] == 3
    # 按入参顺序、重复口照记（去重归调用方——探针只报事实）
    assert [row["port"] for row in report["ports"]] == [free, taken, free]
    assert [row["bindable"] for row in report["ports"]] == [True, False, True]


def test_run_probe_stays_fail_soft_when_the_world_is_unprovable(monkeypatch):
    """入口级 fail-soft：卡面全失败面在场时仍返回完整形状——消费方拿到
    的永远是「未探到」的结构，不是异常。"""
    monkeypatch.setattr(probe.shutil, "which", lambda name: None)
    free = _free_port()
    report = probe.run_probe([free], runner=_ok_runner)
    assert report["cards"]["available"] is False
    assert "PATH" in report["cards"]["reason"]
    assert report["ports"] == [{"port": free, "bindable": True}]
    datetime.fromisoformat(report["probed_at"])


def test_a_per_port_probe_failure_only_marks_that_port(smi_on_path, monkeypatch):
    """单口探针异常不拖垮整份报告：该口 bindable=False＋error 记因，其余
    口与卡面照常——「探针没探到」与「探到被占」在结构里分得开。"""
    real = probe.port_bind_available
    calls = {"n": 0}

    def flaky(port):
        calls["n"] += 1
        if port == 7:
            raise RuntimeError("wsaenum panic")
        return real(port)

    monkeypatch.setattr(probe, "port_bind_available", flaky)
    free = _free_port()
    report = probe.run_probe([free, 7], runner=_ok_runner)
    assert report["cards"]["available"] is True
    by_port = {row["port"]: row for row in report["ports"]}
    assert by_port[free]["bindable"] is True
    assert "error" not in by_port[free]
    assert by_port[7]["bindable"] is False
    assert "wsaenum" in by_port[7]["error"]
    assert calls["n"] == 2


# ------------------------------------------------------------ 库模块纪律


def test_probe_is_not_a_registered_executor():
    """刀A 不进 _MODULES（五查是世界重推导不是 agent 行动）：S1 生产不可见，
    S2a 接线窗才挂——「老路径零 diff」在装载面的体现就是这句断言。"""
    assert "probe" not in _MODULES


def test_probe_module_exports_no_registration_surface():
    """库模块纪律：公开面只有三个取数函数，无 register/executor 形件——
    防接线窗之前被顺手当执行器挂上。"""
    assert set(probe.__all__) == {
        "port_bind_available",
        "probe_cards",
        "run_probe",
    }
    assert not hasattr(probe, "register")


@pytest.mark.parametrize("missing", ["probe_cards", "run_probe"])
def test_public_face_stays_pinned(missing):
    """三个公开函数名冻住：S2a 接线窗按名消费，名字漂了接线窗就得现造。"""
    assert callable(getattr(probe, missing))
