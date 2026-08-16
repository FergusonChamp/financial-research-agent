"""Phase A：Router 条件边 / Memory / Assembler / BM25 / Hybrid / Trace API。"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from agent_base.context import ContextItem, ContextItemType
from agent_base.llm.types import ChatMessage, ChatResult, Role
from agent_base.memory.long_term import MemoryRecord
from agent_base.tracing import TraceCollector
from langgraph_rag.agent.nodes import route_after_router
from langgraph_rag.agent.workflow import build_rag_graph
from langgraph_rag.context.assembler import ContextAssembler
from langgraph_rag.memory import (
    ConversationMemoryAdapter,
    InMemoryVectorStore,
    VectorLongTermMemory,
    turns_to_context_items,
)
from langgraph_rag.retrieval.embedding.fake import FakeEmbedder
from langgraph_rag.retrieval.strategies import (
    BM25RetrievalStrategy,
    DenseVectorRetrievalStrategy,
    HybridRetrievalStrategy,
    create_retrieval_strategy,
)
from langgraph_rag.retrieval.strategies.bm25_index import BM25Document
from langgraph_rag.retrieval.strategies.hybrid import reciprocal_rank_fusion
from langgraph_rag.retrieval.vectorstore.schema import VectorSearchResult
from rag_app.api.server import app
from rag_app.trace_service import get_trace, list_traces


@pytest.mark.asyncio
async def test_router_edge_greeting_direct() -> None:
    strategy = MagicMock()
    strategy.name = "dense"
    strategy.retrieve = AsyncMock(
        return_value=[
            VectorSearchResult(chunk_id="c1", score=0.9, content="should not run")
        ]
    )
    model_router = MagicMock()
    model_router.achat = AsyncMock(
        return_value=ChatResult(
            message=ChatMessage(role=Role.ASSISTANT, content="Hello!"),
            model="mock",
            usage={},
            raw={},
        )
    )
    collector = TraceCollector()
    collector.start_trace("hi")
    graph = build_rag_graph(
        retriever=MagicMock(),
        model_router=model_router,
        model_alias="chat.mock",
        retrieval_strategy=strategy,
        trace_collector=collector,
    )
    out = await graph.ainvoke({"query": "hi"})
    assert out.get("need_rag") is False
    assert out.get("answer") == "Hello!"
    strategy.retrieve.assert_not_called()
    record = collector.end_trace()
    names = [s.name for s in record.spans]
    assert "direct_answer" in names
    assert "retrieval" not in names
    router = next(s for s in record.spans if s.name == "router")
    assert router.metadata.get("route") == "direct"


@pytest.mark.asyncio
async def test_router_edge_knowledge_rag() -> None:
    assert route_after_router({"need_rag": True}) == "load_memory"
    assert route_after_router({"need_rag": False}) == "direct_answer"

    strategy = MagicMock()
    strategy.name = "dense"
    strategy.retrieve = AsyncMock(
        return_value=[
            VectorSearchResult(
                chunk_id="c1",
                score=0.9,
                content="LangGraph checkpoint stores state",
            )
        ]
    )
    model_router = MagicMock()
    model_router.achat = AsyncMock(
        return_value=ChatResult(
            message=ChatMessage(role=Role.ASSISTANT, content="A checkpoint persists state."),
            model="mock",
            usage={},
            raw={},
        )
    )
    collector = TraceCollector()
    collector.start_trace("What is checkpoint in LangGraph?")
    graph = build_rag_graph(
        retriever=MagicMock(),
        model_router=model_router,
        model_alias="chat.mock",
        retrieval_strategy=strategy,
        trace_collector=collector,
    )
    out = await graph.ainvoke({"query": "What is checkpoint in LangGraph?"})
    assert out.get("need_rag") is True
    strategy.retrieve.assert_awaited()
    record = collector.end_trace()
    names = [s.name for s in record.spans]
    assert "retrieval" in names
    assert "direct_answer" not in names
    router = next(s for s in record.spans if s.name == "router")
    assert router.metadata.get("route") == "rag"


@pytest.mark.asyncio
async def test_memory_adapter_turns() -> None:
    mem = ConversationMemoryAdapter()
    await mem.append_turn("s1", "user", "hello")
    await mem.append_turn("s1", "assistant", "hi there")
    turns = await mem.get_turns("s1")
    assert len(turns) == 2
    items = turns_to_context_items(turns)
    assert all(i.type == ContextItemType.MEMORY.value for i in items)


@pytest.mark.asyncio
async def test_vector_long_term_memory_fake_store() -> None:
    embedder = FakeEmbedder(dimension=8)
    store = InMemoryVectorStore()
    ltm = VectorLongTermMemory(embedder, store)
    await ltm.write(
        MemoryRecord(id="m1", content="User prefers concise answers"),
        tenant_id="t1",
    )
    hits = await ltm.search("concise answers", tenant_id="t1", top_k=3)
    assert hits
    assert "concise" in hits[0].content.lower()


def test_context_assembler_priority_and_filter() -> None:
    items = [
        ContextItem(
            id="r1",
            type=ContextItemType.RETRIEVAL.value,
            content="chunk",
            priority=10,
        ),
        ContextItem(
            id="m1",
            type=ContextItemType.MEMORY.value,
            content="mem",
            priority=80,
        ),
        ContextItem(
            id="u1",
            type=ContextItemType.USER.value,
            content="q",
            priority=90,
        ),
    ]
    asm = ContextAssembler()
    gen = asm.assemble(items, node="generation")
    assert [i.id for i in gen] == ["u1", "m1", "r1"]
    ret = asm.assemble(items, node="retrieval")
    assert [i.id for i in ret] == ["u1"]
    assert all(i.type != ContextItemType.RETRIEVAL.value for i in ret)
    ver = asm.assemble(items, node="verification")
    assert {i.type for i in ver} <= {
        ContextItemType.RETRIEVAL.value,
        ContextItemType.SYSTEM.value,
        ContextItemType.MEMORY.value,
    }


@pytest.mark.asyncio
async def test_bm25_ranking() -> None:
    docs = [
        BM25Document("a", "langgraph checkpoint persistence", {"source_path": "a.md"}),
        BM25Document("b", "unrelated cooking recipe", {"source_path": "b.md"}),
        BM25Document("c", "checkpoint concept in langgraph", {"source_path": "c.md"}),
    ]
    strategy = BM25RetrievalStrategy(documents=docs)
    out = await strategy.retrieve(["langgraph checkpoint"], top_k=2)
    assert len(out) == 2
    assert out[0].chunk_id in {"a", "c"}
    assert out[0].score >= out[1].score


@pytest.mark.asyncio
async def test_hybrid_rrf_merge() -> None:
    dense = [
        VectorSearchResult(chunk_id="a", score=0.9, content="a"),
        VectorSearchResult(chunk_id="b", score=0.8, content="b"),
    ]
    bm25 = [
        VectorSearchResult(chunk_id="b", score=5.0, content="b"),
        VectorSearchResult(chunk_id="c", score=4.0, content="c"),
    ]
    fused = reciprocal_rank_fusion([dense, bm25], top_k=3)
    ids = [x.chunk_id for x in fused]
    assert "b" in ids  # appears in both → high RRF
    assert ids[0] == "b"

    dense_s = MagicMock()
    dense_s.retrieve = AsyncMock(return_value=dense)
    kw_s = MagicMock()
    kw_s.retrieve = AsyncMock(return_value=bm25)
    hybrid = HybridRetrievalStrategy(dense=dense_s, keyword=kw_s)
    out = await hybrid.retrieve(["q"], top_k=2)
    assert hybrid.name == "hybrid"
    assert len(out) == 2


def test_factory_bm25_hybrid() -> None:
    docs = [BM25Document("x", "hello world", {})]
    bm25 = create_retrieval_strategy("bm25", bm25_documents=docs)
    assert isinstance(bm25, BM25RetrievalStrategy)
    retriever = MagicMock()
    hybrid = create_retrieval_strategy(
        "hybrid", retriever=retriever, bm25_documents=docs
    )
    assert isinstance(hybrid, HybridRetrievalStrategy)
    assert isinstance(hybrid._dense, DenseVectorRetrievalStrategy)


def test_trace_api(tmp_path: Path) -> None:
    tid = "phasea001"
    payload = {
        "trace_id": tid,
        "query": "What is checkpoint?",
        "status": "ok",
        "created_at": "2026-01-01T00:00:00Z",
        "spans": [
            {
                "span_id": "s1",
                "name": "router",
                "status": "ok",
                "duration_ms": 1.2,
                "input": {"query": "What is checkpoint?"},
                "output": {"need_rag": True, "route": "rag"},
                "metadata": {"route": "rag"},
            }
        ],
        "metadata": {"retrieval_method": "dense"},
    }
    path = tmp_path / f"trace_{tid}.json"
    path.write_text(
        __import__("json").dumps(payload),
        encoding="utf-8",
    )
    listed = list_traces(tmp_path, limit=10)
    assert listed and listed[0]["trace_id"] == tid
    loaded = get_trace(tid, tmp_path)
    assert loaded is not None
    assert loaded["spans"][0]["name"] == "router"

    # FastAPI with monkeypatched dir via dependency: call service already tested;
    # hit API with default dir may be empty — still smoke import
    client = TestClient(app)
    res = client.get("/api/traces")
    assert res.status_code == 200
    assert "traces" in res.json()
    missing = client.get("/api/traces/does-not-exist")
    assert missing.status_code == 404
