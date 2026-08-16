"""内部 Trace 数据模型（与 LangGraph / 外部 SaaS 解耦）。"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


def _utcnow() -> datetime:
    return datetime.now(UTC)


class SpanRecord(BaseModel):
    """单次操作跨度（节点 / 子步骤）。"""

    span_id: str = Field(default_factory=lambda: str(uuid4()))
    parent_id: str | None = None
    name: str
    start_time: datetime | None = None
    end_time: datetime | None = None
    duration_ms: float | None = None
    input: Any | None = None
    output: Any | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    status: str = "started"


class TraceRecord(BaseModel):
    """一次端到端请求的追踪记录。"""

    trace_id: str = Field(default_factory=lambda: str(uuid4()))
    created_at: datetime = Field(default_factory=_utcnow)
    query: str = ""
    status: str = "started"
    spans: list[SpanRecord] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
