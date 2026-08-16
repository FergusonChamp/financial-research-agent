"""RAG DAG workflow 单元测试。"""

from __future__ import annotations

from typing import get_type_hints
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent_base.context import ContextItemType
from agent_base.llm.types import ChatMessage, ChatResult, Role
from langgraph_rag.agent.nodes import (
    create_retrieval_node,
    query_enhancer_node,
    rag_router_node,
    rerank_node,
    verification_node,
)
from langgraph_rag.agent.state import RAGAgentState
from langgraph_rag.agent.workflow import build_rag_graph
from langgraph_rag.prompts import PROMPT_ID_RAG_ANSWER_SYSTEM, load_rag_prompt_registry
from langgraph_rag.retrieval.vectorstore.schema import VectorSearchResult


def test_rag_agent_state_fields() -> None:
    hints = get_type_hints(RAGAgentState)
    for key in (
        "query",
        "need_rag",
        "route_reason",
        "rewritten_queries",
        "retrieved_chunks",
        "context_items",
        "messages",
        "answer",
        "verified",
        "verification_result",
        "metadata",
    ):
        assert key in hints


@pytest.mark.asyncio
async def test_rag_router_knowledge_query() -> None:
    out = await rag_router_node({"query": "What is LangGraph?"})
    assert out["need_rag"] is True
    assert out["route_reason"]


@pytest.mark.asyncio
async def test_query_enhancer_passthrough() -> None:
    out = await query_enhancer_node({"query": "  What is checkpoint?  "})
    assert out["rewritten_queries"] == ["What is checkpoint?"]


@pytest.mark.asyncio
async def test_query_enhancer_rejects_blank() -> None:
    with pytest.raises(ValueError, match="query"):
        await query_enhancer_node({"query": "   "})


@pytest.mark.asyncio
async def test_retrieval_node_converts_to_context_items() -> None:
    results = [
        VectorSearchResult(
            chunk_id="c1",
            score=0.9,
            content="LangGraph supports persistence.",
            metadata={"source_path": "a.md"},
        )
    ]
    retriever = MagicMock()
    retriever.retrieve = AsyncMock(return_value=results)
    node = create_retrieval_node(retriever, top_k=3)
    out = await node(
        {"query": "ignored", "rewritten_queries": ["persistence"]}
    )
    assert out["retrieved_chunks"] == results
    assert len(out["context_items"]) == 1
    item = out["context_items"][0]
    assert item.id == "c1"
    assert item.type == ContextItemType.RETRIEVAL
    assert item.content.startswith("LangGraph")
    retriever.retrieve.assert_awaited_once_with("persistence", top_k=3)


@pytest.mark.asyncio
async def test_rerank_passthrough_and_verification() -> None:
    chunks = [
        VectorSearchResult(
            chunk_id="c1",
            score=0.5,
            content="checkpoint stores graph state",
        ),
    ]
    out = await rerank_node({"query": "q", "retrieved_chunks": chunks})
    assert out["retrieved_chunks"] == chunks
    assert len(out["context_items"]) == 1
    verified = await verification_node(
        {
            "answer": "checkpoint stores graph state",
            "context_items": out["context_items"],
        }
    )
    assert verified["verified"] is True
    assert "confidence=" in str(verified["verification_result"])


@pytest.mark.asyncio
async def test_build_rag_graph_ainvoke_end_to_end() -> None:
    results = [
        VectorSearchResult(
            chunk_id="c1",
            score=0.91,
            content="Checkpoint stores graph state.",
        )
    ]
    retriever = MagicMock()
    retriever.retrieve = AsyncMock(return_value=results)
    # dimension check skipped when store has no dimension attr used at init —
    # we pass MagicMock as VectorRetriever duck type for factory only.

    router = MagicMock()
    router.achat = AsyncMock(
        return_value=ChatResult(
            message=ChatMessage(
                role=Role.ASSISTANT,
                content="Checkpoint 用于持久化图状态。",
            ),
            model="mock",
            usage={},
            raw={},
        )
    )

    graph = build_rag_graph(
        retriever=retriever,  # type: ignore[arg-type]
        model_router=router,
        model_alias="chat.default",
        prompt_registry=load_rag_prompt_registry(),
        top_k=2,
    )
    final = await graph.ainvoke({"query": "What is a checkpoint?"})

    assert final["need_rag"] is True
    assert final["rewritten_queries"] == ["What is a checkpoint?"]
    assert final["retrieved_chunks"] == results
    assert final["answer"] == "Checkpoint 用于持久化图状态。"
    assert final.get("verified") is True
    assert "confidence=" in str(final.get("verification_result") or "")
    assert isinstance(final.get("messages"), list)
    router.achat.assert_awaited()
    # system prompt came from registry id
    assert load_rag_prompt_registry().get(PROMPT_ID_RAG_ANSWER_SYSTEM).id == (
        PROMPT_ID_RAG_ANSWER_SYSTEM
    )
