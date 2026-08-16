"""MCP 客户端协议与 NoOp 实现。"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from agent_base.mcp.types import MCPCallResult, MCPToolDescriptor


@runtime_checkable
class MCPClient(Protocol):
    """MCP 客户端抽象；不绑定具体传输（stdio/HTTP）。"""

    async def list_tools(self) -> list[MCPToolDescriptor]:
        ...

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> MCPCallResult:
        ...

    async def close(self) -> None:
        ...


class NoOpMCPClient:
    """便于测试的空客户端。"""

    async def list_tools(self) -> list[MCPToolDescriptor]:
        return []

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> MCPCallResult:
        return MCPCallResult(success=False, error=f"NoOpMCPClient 无工具: {name}")

    async def close(self) -> None:
        return None
