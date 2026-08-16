"""将 AgentNode 适配为 LangGraph 可接受的 async handler。

不 import StateGraph，保持与 LangGraph 弱耦合。
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from agent_base.graph.node import AgentNode
from agent_base.graph.state import AgentState


def as_langgraph_node(
    node: AgentNode,
) -> Callable[[AgentState], Awaitable[dict[str, Any]]]:
    """包装 AgentNode.execute，供 StateGraph.add_node 使用。"""

    async def handler(state: AgentState) -> dict[str, Any]:
        return await node.execute(state)

    handler.__name__ = f"lg_{node.node_id}"
    handler.__qualname__ = f"as_langgraph_node.<locals>.{handler.__name__}"
    return handler
