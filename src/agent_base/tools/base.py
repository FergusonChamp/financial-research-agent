"""工具协议与基类。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from agent_base.agent_core.context import RunContext
from agent_base.tools.spec import ToolSpec


@dataclass
class ToolResult:
    success: bool
    output: Any = None
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Tool(Protocol):
    name: str
    description: str

    def schema(self) -> dict[str, Any]:
        """工具参数的 JSON Schema（input_schema）。"""
        ...

    async def ainvoke(self, args: dict[str, Any], ctx: RunContext) -> ToolResult:
        ...


class BaseTool(ABC):
    """便于实现具体工具的抽象基类，支持统一 ToolSpec。"""

    name: str
    description: str = ""
    # 输出 JSON Schema（可选）
    output_schema: dict[str, Any] = {}
    # 执行所需权限（默认 * 表示不限制）
    permission: str = "*"
    # 工具级超时（秒）；None 表示使用执行器默认值
    timeout: float | None = None

    @abstractmethod
    def schema(self) -> dict[str, Any]:
        """返回 input_schema。"""
        ...

    @abstractmethod
    async def ainvoke(self, args: dict[str, Any], ctx: RunContext) -> ToolResult:
        ...

    @property
    def spec(self) -> ToolSpec:
        """导出统一 ToolSpec。"""
        return ToolSpec(
            name=self.name,
            description=self.description,
            input_schema=self.schema(),
            output_schema=dict(self.output_schema or {}),
            permission=self.permission,
            timeout=self.timeout,
        )
