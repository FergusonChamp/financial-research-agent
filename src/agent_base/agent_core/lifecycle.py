"""Agent 生命周期钩子协议。"""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class AgentLifecycle(Protocol):
    """Agent 初始化 / 销毁相关的可选钩子。"""

    async def setup(self) -> None:
        """首次运行前初始化资源。"""
        ...

    async def shutdown(self) -> None:
        """Agent 不再使用后释放资源。"""
        ...
