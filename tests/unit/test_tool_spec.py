"""ToolSpec 与执行器权限 / 超时测试。"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from agent_base.agent_core.context import RunContext
from agent_base.tools.base import BaseTool, ToolResult
from agent_base.tools.builtin import EchoTool
from agent_base.tools.executor import ToolExecutor
from agent_base.tools.registry import ToolRegistry
from agent_base.tools.spec import ToolSpec


class RestrictedTool(BaseTool):
    name = "secret"
    description = "需要权限"
    permission = "tool.secret"
    timeout = 0.05

    def schema(self) -> dict[str, Any]:
        return {"type": "object", "properties": {}}

    async def ainvoke(self, args: dict[str, Any], ctx: RunContext) -> ToolResult:
        await asyncio.sleep(0.2)
        return ToolResult(success=True, output="done")


def test_echo_spec() -> None:
    tool = EchoTool()
    spec = tool.spec
    assert isinstance(spec, ToolSpec)
    assert spec.name == "echo"
    assert "message" in spec.input_schema["properties"]


@pytest.mark.asyncio
async def test_permission_denied() -> None:
    registry = ToolRegistry()
    registry.register(RestrictedTool())
    executor = ToolExecutor(registry)
    result = await executor.execute("secret", {}, RunContext(permissions=[]))
    assert result.success is False
    assert "缺少权限" in (result.error or "")


@pytest.mark.asyncio
async def test_tool_timeout_from_spec() -> None:
    registry = ToolRegistry()
    registry.register(RestrictedTool())
    executor = ToolExecutor(registry, default_timeout=10.0)
    result = await executor.execute(
        "secret",
        {},
        RunContext(permissions=["tool.secret"]),
    )
    assert result.success is False
    assert "超时" in (result.error or "")
