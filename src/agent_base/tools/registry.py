"""工具注册表 — 注册 / 发现 / 按 Agent 白名单过滤。"""

from __future__ import annotations

from agent_base.tools.base import Tool


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool 已注册: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError as exc:
            raise KeyError(f"未知工具: {name}") from exc

    def list(self, whitelist: list[str] | None = None) -> list[Tool]:
        if whitelist is None:
            return list(self._tools.values())
        return [self._tools[n] for n in whitelist if n in self._tools]

    def names(self) -> list[str]:
        return sorted(self._tools)

    def clear(self) -> None:
        self._tools.clear()
