"""LLMNode：Prompt 注入 → Context 拼装 → ModelRouter 调用。"""

from __future__ import annotations

from typing import Any

from agent_base.context import ContextBuilder, ContextItem, ContextItemType
from agent_base.graph.node import AgentNode
from agent_base.graph.state import AgentState
from agent_base.llm.router import ModelRouter
from agent_base.llm.types import ChatMessage, Role
from agent_base.prompt_injection import NodePromptBinding, PromptInjector


class LLMNode(AgentNode):
    """将 state 中的上下文与节点 system prompt 拼装后调用 LLM。"""

    def __init__(
        self,
        node_id: str,
        *,
        prompt_binding: NodePromptBinding,
        prompt_injector: PromptInjector,
        context_builder: ContextBuilder,
        model_router: ModelRouter,
        model_alias: str,
    ) -> None:
        super().__init__(node_id)
        if not model_alias or not model_alias.strip():
            raise ValueError("model_alias 不能为空")
        self._prompt_binding = prompt_binding
        self._prompt_injector = prompt_injector
        self._context_builder = context_builder
        self._model_router = model_router
        self._model_alias = model_alias

    async def execute(self, state: AgentState) -> dict[str, Any]:
        items: list[ContextItem] = [
            self._prompt_injector.inject(self._prompt_binding),
        ]
        for raw in state.get("context_items") or []:
            if isinstance(raw, ContextItem):
                items.append(raw)
            elif isinstance(raw, dict):
                items.append(ContextItem.model_validate(raw))
            else:
                raise TypeError(
                    f"context_items 元素须为 ContextItem 或 dict，收到 {type(raw)!r}"
                )

        query = (state.get("query") or "").strip()
        if query:
            items.append(
                ContextItem(
                    id=f"{self.node_id}:user_query",
                    type=ContextItemType.USER,
                    content=query,
                    priority=0,
                )
            )

        built = self._context_builder.build(items)
        messages = [
            ChatMessage(role=Role(m["role"]), content=m["content"]) for m in built
        ]
        result = await self._model_router.achat(self._model_alias, messages)
        content = result.message.content if result.message else None
        return {"output": content}
