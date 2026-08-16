"""MCP 通用结构（传输无关）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class MCPToolDescriptor:
    """MCP 工具描述，用于适配为 agent_base ToolSpec。"""

    name: str
    description: str = ""
    input_schema: dict[str, Any] = field(
        default_factory=lambda: {"type": "object", "properties": {}},
    )
    output_schema: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class MCPCallResult:
    """MCP 工具调用结果。"""

    success: bool
    content: Any = None
    error: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)
