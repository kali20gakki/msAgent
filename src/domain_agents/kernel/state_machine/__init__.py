"""Declarative kernel state machine: 5 milestone states + aborted terminal.

脚本只维护状态迁移、状态 JSON 生成/校验、源码快照与断点续跑；
热点选择、改码、测试与压测全部归 Agent 自主决策。
"""

from .engine import Engine
from .spec import SCHEMA_VERSION, STATES, TRANSITIONS

__all__ = ["Engine", "SCHEMA_VERSION", "STATES", "TRANSITIONS"]
