"""Unified standalone role SDK; importing this package does not start an agent."""

from .config import AgentConfig, ResolvedRole
from .models import (
    AgentCall,
    AgentResult,
    BackendSpec,
    MCPServerSpec,
    SkillSpec,
    SubagentSpec,
    ToolPolicy,
    ToolRegistry,
)
from .sdk import AgentSDK

__all__ = [
    "AgentCall",
    "AgentConfig",
    "AgentResult",
    "AgentSDK",
    "BackendSpec",
    "MCPServerSpec",
    "ResolvedRole",
    "SkillSpec",
    "SubagentSpec",
    "ToolPolicy",
    "ToolRegistry",
]
