"""将 MCP 工具描述适配为 agent_base Tool / ToolSpec。"""

from __future__ import annotations

from typing import Any

from agent_base.agent_core.context import RunContext
from agent_base.mcp.client import MCPClient
from agent_base.mcp.types import MCPToolDescriptor
from agent_base.tools.base import BaseTool, ToolResult
from agent_base.tools.spec import ToolSpec


class MCPToolAdapter(BaseTool):
    """
    把 MCP 工具桥接为本地 Tool。

    调用时转发到 MCPClient.call_tool。
    """

    def __init__(self, descriptor: MCPToolDescriptor, client: MCPClient) -> None:
        self.name = descriptor.name
        self.description = descriptor.description
        self._descriptor = descriptor
        self._client = client
        self.output_schema = dict(descriptor.output_schema or {})
        self.permission = "*"
        self.timeout = None

    def schema(self) -> dict[str, Any]:
        return dict(self._descriptor.input_schema)

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=self.name,
            description=self.description,
            input_schema=self.schema(),
            output_schema=self.output_schema,
            permission=self.permission,
            timeout=self.timeout,
        )

    async def ainvoke(self, args: dict[str, Any], ctx: RunContext) -> ToolResult:
        result = await self._client.call_tool(self.name, args)
        if not result.success:
            return ToolResult(success=False, error=result.error, metadata={"raw": result.raw})
        return ToolResult(success=True, output=result.content, metadata={"raw": result.raw})


def descriptors_to_tools(
    descriptors: list[MCPToolDescriptor],
    client: MCPClient,
) -> list[MCPToolAdapter]:
    """批量将 MCP 描述转为 Tool 适配器。"""
    return [MCPToolAdapter(d, client) for d in descriptors]
