"""ToolExecutor + Guard 注入测试。"""

from __future__ import annotations

import pytest

from agent_base.agent_core.context import RunContext
from agent_base.security.guard import GuardResult
from agent_base.tools.builtin import EchoTool
from agent_base.tools.executor import ToolExecutor
from agent_base.tools.registry import ToolRegistry


class DenyEchoGuard:
    async def check_input(self, ctx, payload):
        return GuardResult(allowed=True)

    async def check_tool_call(self, ctx, tool_name, args):
        if tool_name == "echo":
            return GuardResult(allowed=False, reason="禁止 echo")
        return GuardResult(allowed=True)

    async def check_output(self, ctx, payload):
        return GuardResult(allowed=True)


@pytest.mark.asyncio
async def test_executor_guard_denies_tool() -> None:
    registry = ToolRegistry()
    registry.register(EchoTool())
    executor = ToolExecutor(registry, guard=DenyEchoGuard())
    result = await executor.execute("echo", {"message": "x"}, RunContext(permissions=["*"]))
    assert result.success is False
    assert "禁止 echo" in (result.error or "")
