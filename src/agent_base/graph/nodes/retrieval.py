"""RetrievalNode：通过可注入 retrieve 回调填充 context_items。

不依赖 langgraph_rag；业务侧自行包装 VectorRetriever + converter。
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from agent_base.context import ContextItem
from agent_base.graph.node import AgentNode
from agent_base.graph.state import AgentState

RetrieveFn = Callable[[str], Awaitable[list[ContextItem]]]


class RetrievalNode(AgentNode):
    """从 state.query 检索并写回 context_items。"""

    def __init__(
        self,
        node_id: str,
        *,
        retrieve: RetrieveFn,
    ) -> None:
        super().__init__(node_id)
        self._retrieve = retrieve

    async def execute(self, state: AgentState) -> dict[str, Any]:
        query = state.get("query")
        if query is None or not str(query).strip():
            raise ValueError("state.query 不能为空")
        items = await self._retrieve(str(query).strip())
        return {"context_items": items}
