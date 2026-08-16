"""Context Engineering 数据协议。

与 agent_core.context.RunContext（租户/追踪横切）无关：
本模块描述「即将送入 LLM 的多源内容片段」。
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class ContextItemType(StrEnum):
    """常用上下文条目类型；业务仍可用普通字符串扩展。"""

    SYSTEM = "system"
    USER = "user"
    RETRIEVAL = "retrieval"
    MEMORY = "memory"
    TOOL = "tool"
    STATE = "state"


class ContextItem(BaseModel):
    """单条上下文片段（检索 / 记忆 / 工具结果等均可包装为此结构）。"""

    id: str
    type: str = Field(description="建议使用 ContextItemType 取值")
    content: str
    priority: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)
