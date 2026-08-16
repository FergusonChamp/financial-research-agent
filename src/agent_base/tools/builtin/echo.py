"""用于冒烟测试的内置 echo 工具。"""

from __future__ import annotations

from typing import Any

from agent_base.agent_core.context import RunContext
from agent_base.tools.base import BaseTool, ToolResult


class EchoTool(BaseTool):
    name = "echo"
    description = "原样返回输入消息（冒烟 / 演示工具）。"
    permission = "*"
    timeout = None
    output_schema = {
        "type": "object",
        "properties": {
            "echo": {"type": "string"},
            "tenant": {"type": "string"},
        },
    }

    def schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {"message": {"type": "string"}},
            "required": ["message"],
        }

    async def ainvoke(self, args: dict[str, Any], ctx: RunContext) -> ToolResult:
        return ToolResult(
            success=True,
            output={"echo": args.get("message", ""), "tenant": ctx.tenant_id},
        )
