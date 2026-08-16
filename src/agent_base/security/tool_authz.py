"""工具级授权。"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from agent_base.agent_core.context import RunContext


@runtime_checkable
class ToolAuthorization(Protocol):
    async def check(self, ctx: RunContext, tool_name: str, args: dict[str, Any]) -> bool:
        ...


class AllowAllToolAuthorization:
    async def check(self, ctx: RunContext, tool_name: str, args: dict[str, Any]) -> bool:
        return True


class WhitelistToolAuthorization:
    """允许 RunContext.permissions 或显式白名单中列出的工具。"""

    def __init__(self, whitelist: list[str] | None = None) -> None:
        self.whitelist = set(whitelist or [])

    async def check(self, ctx: RunContext, tool_name: str, args: dict[str, Any]) -> bool:
        if "*" in ctx.permissions or tool_name in ctx.permissions:
            return True
        if self.whitelist and tool_name in self.whitelist:
            return True
        if not self.whitelist and not ctx.permissions:
            return True
        return False
