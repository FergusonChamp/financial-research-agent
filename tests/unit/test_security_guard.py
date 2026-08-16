"""Security Guard 测试。"""

from __future__ import annotations

import pytest

from agent_base.agent_core.context import RunContext
from agent_base.security import AllowAllGuard, CompositeGuard, GuardResult


class DenyToolGuard:
    async def check_input(self, ctx, payload):
        return GuardResult(allowed=True)

    async def check_tool_call(self, ctx, tool_name, args):
        if tool_name == "bad":
            return GuardResult(allowed=False, reason="禁止工具")
        return GuardResult(allowed=True)

    async def check_output(self, ctx, payload):
        return GuardResult(allowed=True)


@pytest.mark.asyncio
async def test_allow_all_and_composite_short_circuit() -> None:
    ctx = RunContext()
    allow = AllowAllGuard()
    assert (await allow.check_input(ctx, "x")).allowed is True

    composite = CompositeGuard([AllowAllGuard(), DenyToolGuard()])
    ok = await composite.check_tool_call(ctx, "echo", {})
    assert ok.allowed is True
    denied = await composite.check_tool_call(ctx, "bad", {})
    assert denied.allowed is False
    assert denied.reason == "禁止工具"
