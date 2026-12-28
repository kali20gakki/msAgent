"""characterization 包装载面：语料发现 + 参数化。

语料登记表的解析/对账在 ``corpus_registry.py``（与 tests/tuner/migration/ 共享，
单一事实源）；此处只做两件事：

1. 开包对账（import 时点不合适——pytest 收集阶段就该把登记面问题炸出来，
   故放在 session 级 fixture，任何用例跑之前先对账）；
2. ``fixture_dir`` 参数化：**active 且在盘**的语料各一个用例；空集＝零用例
   （不是绿——收口门脚本把「active 语料数 = 0」单列为红，语料缺位不得被
   零用例的绿溜过去）。
"""

from __future__ import annotations

import pytest

import corpus_registry


@pytest.fixture(scope="session", autouse=True)
def _registry_consistent():
    """开包先对账：登记表 ↔ 盘面（active 缺席/盘上未登记，当场红）。"""
    corpus_registry.assert_registry_consistent()


def pytest_generate_tests(metafunc):
    if "fixture_dir" not in metafunc.fixturenames:
        return
    corpus = corpus_registry.active_fixtures()
    metafunc.parametrize(
        "fixture_dir", corpus, ids=[entry.name for entry in corpus]
    )
