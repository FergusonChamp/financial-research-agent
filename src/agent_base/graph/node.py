"""AgentNode：业务图节点的最小抽象。

不负责 edge / 调度 / checkpoint；由 LangGraph 编排。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from agent_base.graph.state import AgentState


class AgentNode(ABC):
    """一个可执行业务节点；返回对 state 的部分更新 dict。"""

    def __init__(self, node_id: str) -> None:
        if not node_id or not node_id.strip():
            raise ValueError("node_id 不能为空")
        self.node_id = node_id

    @abstractmethod
    async def execute(self, state: AgentState) -> dict[str, Any]:
        """执行节点逻辑，返回要合并进 AgentState 的字段。"""
