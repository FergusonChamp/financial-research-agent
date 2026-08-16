"""Agent 工程基础框架 — Shared Kernel。"""

from agent_base.agent_core.base import BaseAgent
from agent_base.agent_core.config import AgentConfig
from agent_base.agent_core.context import RunContext
from agent_base.agent_core.metadata import AgentMetadata

__all__ = [
    "AgentConfig",
    "AgentMetadata",
    "BaseAgent",
    "RunContext",
]

__version__ = "0.1.0"
