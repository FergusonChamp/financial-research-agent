"""统一工具元数据 Schema。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolSpec:
    """
    统一工具描述。

    字段：name / description / input_schema / output_schema / permission / timeout
    """

    name: str
    description: str = ""
    input_schema: dict[str, Any] = field(
        default_factory=lambda: {"type": "object", "properties": {}},
    )
    output_schema: dict[str, Any] = field(default_factory=dict)
    permission: str = "*"
    timeout: float | None = None
