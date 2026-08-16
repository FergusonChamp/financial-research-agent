"""安全 Guard：输入 / 工具调用 / 输出检查扩展点。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from agent_base.agent_core.context import RunContext


@dataclass
class GuardResult:
    """Guard 检查结果。"""

    allowed: bool
    reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Guard(Protocol):
    """输入 / 工具调用 / 输出三阶段检查。"""

    async def check_input(self, ctx: RunContext, payload: Any) -> GuardResult:
        ...

    async def check_tool_call(
        self,
        ctx: RunContext,
        tool_name: str,
        args: dict[str, Any],
    ) -> GuardResult:
        ...

    async def check_output(self, ctx: RunContext, payload: Any) -> GuardResult:
        ...


class AllowAllGuard:
    """默认放行 Guard。"""

    async def check_input(self, ctx: RunContext, payload: Any) -> GuardResult:
        return GuardResult(allowed=True)

    async def check_tool_call(
        self,
        ctx: RunContext,
        tool_name: str,
        args: dict[str, Any],
    ) -> GuardResult:
        return GuardResult(allowed=True)

    async def check_output(self, ctx: RunContext, payload: Any) -> GuardResult:
        return GuardResult(allowed=True)


class CompositeGuard:
    """组合多个 Guard，任一拒绝则短路返回。"""

    def __init__(self, guards: list[Guard] | None = None) -> None:
        self.guards = list(guards or [])

    async def check_input(self, ctx: RunContext, payload: Any) -> GuardResult:
        for guard in self.guards:
            result = await guard.check_input(ctx, payload)
            if not result.allowed:
                return result
        return GuardResult(allowed=True)

    async def check_tool_call(
        self,
        ctx: RunContext,
        tool_name: str,
        args: dict[str, Any],
    ) -> GuardResult:
        for guard in self.guards:
            result = await guard.check_tool_call(ctx, tool_name, args)
            if not result.allowed:
                return result
        return GuardResult(allowed=True)

    async def check_output(self, ctx: RunContext, payload: Any) -> GuardResult:
        for guard in self.guards:
            result = await guard.check_output(ctx, payload)
            if not result.allowed:
                return result
        return GuardResult(allowed=True)
