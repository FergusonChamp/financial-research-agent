"""AgentNode / LLMNode / RetrievalNode / as_langgraph_node 单元测试。"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent_base.context import ContextBuilder, ContextItem, ContextItemType
from agent_base.graph import (
    AgentNode,
    AgentState,
    LLMNode,
    RetrievalNode,
    as_langgraph_node,
)
from agent_base.llm.types import ChatMessage, ChatResult, Role
from agent_base.prompt_injection import NodePromptBinding


def test_agent_node_cannot_instantiate() -> None:
    with pytest.raises(TypeError):
        AgentNode("x")  # type: ignore[abstract]


@pytest.mark.asyncio
async def test_dummy_node_returns_empty_update() -> None:
    class DummyNode(AgentNode):
        async def execute(self, state: AgentState) -> dict[str, Any]:
            return {}

    assert await DummyNode("dummy").execute({}) == {}


@pytest.mark.asyncio
async def test_llm_node_call_chain() -> None:
    system_item = ContextItem(
        id="answer:rag_system",
        type=ContextItemType.SYSTEM,
        content="你是助手。",
        priority=100,
    )
    injector = MagicMock()
    injector.inject.return_value = system_item

    builder = MagicMock(spec=ContextBuilder)
    builder.build.return_value = [
        {"role": "system", "content": "你是助手。"},
        {"role": "user", "content": "什么是 checkpoint？"},
    ]

    router = MagicMock()
    router.achat = AsyncMock(
        return_value=ChatResult(
            message=ChatMessage(role=Role.ASSISTANT, content="checkpoint 用于持久化。"),
            model="mock-model",
            usage={},
            raw={},
        )
    )

    binding = NodePromptBinding(node_id="answer", prompt_id="rag_system")
    node = LLMNode(
        "answer",
        prompt_binding=binding,
        prompt_injector=injector,
        context_builder=builder,
        model_router=router,
        model_alias="chat.default",
    )

    retrieval_item = ContextItem(
        id="c1",
        type=ContextItemType.RETRIEVAL,
        content="docs...",
        priority=99,
    )
    state: AgentState = {
        "query": "什么是 checkpoint？",
        "context_items": [retrieval_item],
    }
    out = await node.execute(state)

    assert out == {"output": "checkpoint 用于持久化。"}
    injector.inject.assert_called_once_with(binding)
    builder.build.assert_called_once()
    built_items = builder.build.call_args.args[0]
    assert built_items[0] is system_item
    assert built_items[1] is retrieval_item
    assert built_items[2].type == ContextItemType.USER
    assert built_items[2].content == "什么是 checkpoint？"
    router.achat.assert_awaited_once()
    alias, messages = router.achat.await_args.args[:2]
    assert alias == "chat.default"
    assert messages[0].role == Role.SYSTEM
    assert messages[1].role == Role.USER


@pytest.mark.asyncio
async def test_retrieval_node_fills_context_items() -> None:
    items = [
        ContextItem(
            id="c1",
            type=ContextItemType.RETRIEVAL,
            content="hit",
            priority=100,
        )
    ]
    retrieve = AsyncMock(return_value=items)
    node = RetrievalNode("retrieve", retrieve=retrieve)
    out = await node.execute({"query": "LangGraph persistence"})
    assert out == {"context_items": items}
    retrieve.assert_awaited_once_with("LangGraph persistence")


@pytest.mark.asyncio
async def test_retrieval_node_rejects_blank_query() -> None:
    node = RetrievalNode("retrieve", retrieve=AsyncMock())
    with pytest.raises(ValueError, match="query"):
        await node.execute({"query": "  "})


@pytest.mark.asyncio
async def test_as_langgraph_node_forwards_execute() -> None:
    class EchoNode(AgentNode):
        async def execute(self, state: AgentState) -> dict[str, Any]:
            return {"output": state.get("query")}

    handler = as_langgraph_node(EchoNode("echo"))
    assert await handler({"query": "hi"}) == {"output": "hi"}
