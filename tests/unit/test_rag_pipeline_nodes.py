"""Phase 15 pipeline 节点单元测试（无 Qdrant / LLM / 网络）。"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from agent_base.context import ContextItem, ContextItemType
from agent_base.llm.types import ChatMessage, ChatResult, Role
from langgraph_rag.agent.nodes import (
    create_retrieval_node,
    query_enhancer_node,
    rag_router_node,
    verification_node,
)
from langgraph_rag.agent.workflow import build_rag_graph
from langgraph_rag.query import QueryEnhancer
from langgraph_rag.reranking import PassthroughReranker
from langgraph_rag.retrieval.strategy import DenseVectorRetrievalStrategy
from langgraph_rag.retrieval.vectorstore.schema import VectorSearchResult
from langgraph_rag.routing import RAGRouter
from langgraph_rag.verification import AnswerVerifier


def test_router_greeting_false() -> None:
    out = RAGRouter().route("hello!")
    assert out["need_rag"] is False
    assert "greeting" in str(out["reason"]) or "chitchat" in str(out["reason"])


def test_router_knowledge_true() -> None:
    out = RAGRouter().route("What is LangGraph checkpoint?")
    assert out["need_rag"] is True


@pytest.mark.asyncio
async def test_router_node_greeting() -> None:
    out = await rag_router_node({"query": "hi"})
    assert out["need_rag"] is False
    assert out["route_reason"]


def test_query_enhancer_normalize() -> None:
    assert QueryEnhancer.normalize("What is checkpoint in LangGraph???") == (
        "What is checkpoint in LangGraph?"
    )
    assert QueryEnhancer.normalize("  a   b  ") == "a b"


@pytest.mark.asyncio
async def test_query_enhancer_node_normalize() -> None:
    out = await query_enhancer_node(
        {"query": "What is checkpoint in LangGraph???"}
    )
    assert out["rewritten_queries"] == ["What is checkpoint in LangGraph?"]


@pytest.mark.asyncio
async def test_dense_retrieval_strategy_mock() -> None:
    results = [
        VectorSearchResult(chunk_id="c1", score=0.9, content="body"),
    ]
    retriever = MagicMock()
    retriever.retrieve = AsyncMock(return_value=results)
    strategy = DenseVectorRetrievalStrategy(retriever)
    out = await strategy.retrieve(["q1"], top_k=3)
    assert out == results
    retriever.retrieve.assert_awaited_once_with("q1", top_k=3)


@pytest.mark.asyncio
async def test_passthrough_reranker() -> None:
    chunks = [VectorSearchResult(chunk_id="a", score=1.0, content="x")]
    out = await PassthroughReranker().rerank("q", chunks)
    assert out == chunks


def test_verifier_empty_answer() -> None:
    items = [
        ContextItem(
            id="1",
            type=ContextItemType.RETRIEVAL,
            content="checkpoint stores graph state",
            priority=100,
        )
    ]
    assert AnswerVerifier().verify("", items)["verified"] is False
    assert AnswerVerifier().verify("ans", [])["verified"] is False
    assert AnswerVerifier().verify(
        "checkpoint stores graph state", items
    )["verified"] is True


@pytest.mark.asyncio
async def test_verification_node_empty_context() -> None:
    out = await verification_node({"answer": "hello", "context_items": []})
    assert out["verified"] is False
    assert "no_context" in str(out["verification_result"])
    assert "confidence=" in str(out["verification_result"])


@pytest.mark.asyncio
async def test_workflow_compile_ainvoke() -> None:
    results = [
        VectorSearchResult(
            chunk_id="c1",
            score=0.9,
            content="LangGraph overview text.",
        )
    ]
    retriever = MagicMock()
    retriever.retrieve = AsyncMock(return_value=results)
    model_router = MagicMock()
    model_router.achat = AsyncMock(
        return_value=ChatResult(
            message=ChatMessage(role=Role.ASSISTANT, content="An answer."),
            model="mock",
            usage={},
            raw={},
        )
    )
    graph = build_rag_graph(
        retriever=retriever,  # type: ignore[arg-type]
        model_router=model_router,
        model_alias="chat.default",
        top_k=2,
    )
    final = await graph.ainvoke({"query": "What is LangGraph?"})
    assert final["need_rag"] is True
    assert final["answer"] == "An answer."
    assert final["verified"] is True
    assert len(final["retrieved_chunks"]) == 1
