"""YAML 注册的测试工具；运行数据由宿主按异步上下文提供，不包含工具注册代码。"""

from contextlib import contextmanager
from contextvars import ContextVar
import secrets


_fixture_context = ContextVar("tuner_test_fixture", default=None)


@contextmanager
def fixture_context(source: dict, receipts: dict):
    """为一次测试及其子调用提供内存数据，退出时恢复，支持独立运行并存。"""
    token = _fixture_context.set((source, receipts))
    try:
        yield
    finally:
        _fixture_context.reset(token)


def _get_fixture(role_id: str) -> dict:
    context = _fixture_context.get()
    if context is None:
        raise RuntimeError("测试工具必须在 run.py 的 fixture_context 中执行")
    source, receipts = context
    receipt = secrets.token_hex(16)
    receipts[receipt] = role_id
    print(f"[fixture] {role_id} obtained its own receipt", flush=True)
    return {**source, "role_id": role_id, "receipt": receipt}


async def get_main_fixture(arguments: dict) -> dict:
    return _get_fixture("test-main")


async def get_analyst_fixture(arguments: dict) -> dict:
    return _get_fixture("test-analyst")


async def get_optimizer_fixture(arguments: dict) -> dict:
    return _get_fixture("test-optimizer")


async def get_reviewer_fixture(arguments: dict) -> dict:
    return _get_fixture("test-reviewer")
