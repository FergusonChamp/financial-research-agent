"""Agent 元数据 — 静态身份信息，不含运行时状态。"""

from __future__ import annotations

from pydantic import BaseModel, Field


class AgentMetadata(BaseModel):
    """描述 Agent 身份，用于发现与文档。"""

    id: str
    name: str
    version: str = "0.1.0"
    owner: str = ""
    description: str = ""
    tags: list[str] = Field(default_factory=list)
    capabilities: list[str] = Field(default_factory=list)
