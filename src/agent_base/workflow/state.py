"""最小共享 LangGraph 状态约定 — 业务图可自行扩展。"""

from __future__ import annotations

from operator import add
from typing import Annotated, Any, TypedDict


class BaseAgentState(TypedDict, total=False):
    """
    所有 Agent 应遵守的最小字段。

    业务项目扩展此 TypedDict；不强加单一全局 schema。
    """

    messages: Annotated[list[Any], add]
    error: str | None
    metadata: dict[str, Any]
