"""MCP 服务端协议占位（不实现真实传输）。"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from agent_base.mcp.types import MCPToolDescriptor


@runtime_checkable
class MCPServer(Protocol):
    """MCP Server 占位接口。"""

    async def register_tool(self, descriptor: MCPToolDescriptor, handler: Any) -> None:
        ...

    async def serve(self) -> None:
        ...

    async def shutdown(self) -> None:
        ...


class NoOpMCPServer:
    """空 Server，仅供接口对齐与测试。"""

    def __init__(self) -> None:
        self._tools: dict[str, MCPToolDescriptor] = {}

    async def register_tool(self, descriptor: MCPToolDescriptor, handler: Any) -> None:
        self._tools[descriptor.name] = descriptor

    async def serve(self) -> None:
        return None

    async def shutdown(self) -> None:
        self._tools.clear()
