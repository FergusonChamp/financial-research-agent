"""带超时、授权与可选 Guard 的工具执行器。"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from agent_base.agent_core.context import RunContext
from agent_base.tools.base import ToolResult
from agent_base.tools.registry import ToolRegistry

if TYPE_CHECKING:
    from agent_base.security.guard import Guard
    from agent_base.security.tool_authz import ToolAuthorization


class ToolExecutor:
    """
    执行优先级：
    1. ToolAuthorization（若注入）
    2. Guard.check_tool_call（若注入）
    3. ToolSpec / 工具 permission 字段与 ctx.permissions 匹配
    4. 使用 tool.timeout 或执行器默认超时
    """

    def __init__(
        self,
        registry: ToolRegistry,
        *,
        authorization: ToolAuthorization | None = None,
        guard: Guard | None = None,
        default_timeout: float = 30.0,
    ) -> None:
        self.registry = registry
        self.authorization = authorization
        self.guard = guard
        self.default_timeout = default_timeout

    async def execute(
        self,
        tool_name: str,
        args: dict[str, Any],
        ctx: RunContext,
        *,
        timeout: float | None = None,
    ) -> ToolResult:
        if self.authorization is not None:
            allowed = await self.authorization.check(ctx, tool_name, args)
            if not allowed:
                return ToolResult(success=False, error=f"工具 '{tool_name}' 未授权")

        if self.guard is not None:
            result = await self.guard.check_tool_call(ctx, tool_name, args)
            if not result.allowed:
                return ToolResult(
                    success=False,
                    error=result.reason or f"工具 '{tool_name}' 被 Guard 拒绝",
                    metadata=dict(result.metadata),
                )

        tool = self.registry.get(tool_name)

        permission = getattr(tool, "permission", "*")
        if permission != "*" and permission not in ctx.permissions and "*" not in ctx.permissions:
            return ToolResult(
                success=False,
                error=f"工具 '{tool_name}' 缺少权限 '{permission}'",
            )

        tool_timeout = getattr(tool, "timeout", None)
        limit = (
            timeout
            if timeout is not None
            else (tool_timeout if tool_timeout is not None else self.default_timeout)
        )
        try:
            return await asyncio.wait_for(tool.ainvoke(args, ctx), timeout=limit)
        except TimeoutError:
            return ToolResult(success=False, error=f"工具 '{tool_name}' 在 {limit}s 后超时")
        except Exception as exc:  # noqa: BLE001
            return ToolResult(success=False, error=str(exc))
