"""MCP 适配器测试。"""

from __future__ import annotations

import pytest

from agent_base.agent_core.context import RunContext
from agent_base.mcp import (
    MCPCallResult,
    MCPToolAdapter,
    MCPToolDescriptor,
    NoOpMCPClient,
    descriptors_to_tools,
)


class FakeClient(NoOpMCPClient):
    async def list_tools(self):
        return [
            MCPToolDescriptor(
                name="ping",
                description="ping",
                input_schema={"type": "object", "properties": {"x": {"type": "string"}}},
            )
        ]

    async def call_tool(self, name: str, arguments: dict):
        return MCPCallResult(success=True, content={"pong": arguments.get("x")})


@pytest.mark.asyncio
async def test_descriptor_to_tool_and_invoke() -> None:
    client = FakeClient()
    tools = descriptors_to_tools(await client.list_tools(), client)
    assert len(tools) == 1
    tool = tools[0]
    assert isinstance(tool, MCPToolAdapter)
    assert tool.spec.name == "ping"
    result = await tool.ainvoke({"x": "1"}, RunContext())
    assert result.success is True
    assert result.output == {"pong": "1"}


@pytest.mark.asyncio
async def test_noop_client() -> None:
    client = NoOpMCPClient()
    assert await client.list_tools() == []
    result = await client.call_tool("x", {})
    assert result.success is False
