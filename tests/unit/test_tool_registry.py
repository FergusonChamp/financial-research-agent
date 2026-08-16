"""ToolRegistry 与 ToolExecutor 单元测试。"""

from __future__ import annotations

import pytest

from agent_base.agent_core.context import RunContext
from agent_base.security.tool_authz import WhitelistToolAuthorization
from agent_base.tools.builtin import EchoTool
from agent_base.tools.executor import ToolExecutor
from agent_base.tools.registry import ToolRegistry


def test_register_and_list() -> None:
    registry = ToolRegistry()
    registry.register(EchoTool())
    assert registry.names() == ["echo"]
    assert registry.list(whitelist=["echo"])[0].name == "echo"
    assert registry.list(whitelist=["missing"]) == []


@pytest.mark.asyncio
async def test_executor_echo() -> None:
    registry = ToolRegistry()
    registry.register(EchoTool())
    executor = ToolExecutor(registry)
    result = await executor.execute(
        "echo",
        {"message": "ping"},
        RunContext(tenant_id="t1"),
    )
    assert result.success is True
    assert result.output["echo"] == "ping"


@pytest.mark.asyncio
async def test_executor_unauthorized() -> None:
    registry = ToolRegistry()
    registry.register(EchoTool())
    executor = ToolExecutor(
        registry,
        authorization=WhitelistToolAuthorization(whitelist=["other"]),
    )
    result = await executor.execute(
        "echo",
        {"message": "x"},
        RunContext(permissions=[]),
    )
    assert result.success is False
    assert "未授权" in (result.error or "")


def test_duplicate_tool() -> None:
    registry = ToolRegistry()
    registry.register(EchoTool())
    with pytest.raises(ValueError, match="已注册"):
        registry.register(EchoTool())
