"""tuner-orchestrator 测试目录的环境钉子。

五查（S2a）起，协调器每 tick 真探一次端口（``state.checks`` 经
``probe.port_bind_available`` 的实际绑定判据）。本套件的 RESOLVED 夹具普遍
写死端口 8000——开发机上若恰有进程占着它，全套件会在第一个判定 tick 集体
停泊 BLOCKED_ENV，测试结果取决于本机当时跑了什么。

任务执行早有 FakeScripts 把环境面钉成已知状态；这里是同一条纪律在世界探针
上的延伸：把「世界怎么样」钉成已知（端口恒可绑），使套件确定性。涉及端口
判定的行为由 test_world_checks.py 显式控制（在本钉之上再钉/注入）；
probe 自身的真绑定行为由 test_probe.py 覆盖（它直调 probe 模块，不经此钉）。
"""

from __future__ import annotations

import pytest

from msagent.tuner_orchestrator.state import checks


@pytest.fixture(autouse=True)
def _pin_world_port_probe(monkeypatch):
    """把五查的端口探针钉成「恒可绑」——世界面确定性，同 FakeScripts 之于任务面。"""
    monkeypatch.setattr(checks, "port_bind_available", lambda port: True)
