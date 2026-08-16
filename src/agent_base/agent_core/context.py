"""单次运行的请求上下文（租户、用户、追踪）。"""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


class RunContext(BaseModel):
    """贯穿单次 Agent 运行的横切上下文。"""

    tenant_id: str = "default"
    user_id: str = "anonymous"
    request_id: str = Field(default_factory=lambda: str(uuid4()))
    trace_id: str | None = None
    session_id: str | None = None
    permissions: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    model_config = {"arbitrary_types_allowed": True}
