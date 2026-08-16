"""Phase 16：Retrieval Strategy / Rerank / ContextSelector / CitationVerifier。"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from agent_base.context import ContextItem, ContextItemType
from agent_base.llm.types import ChatMessage, ChatResult, Role
from agent_base.tracing import TraceCollector
from langgraph_rag.agent.workflow import build_rag_graph
from langgraph_rag.chunking import (
    SELECTABLE_CHUNK_STRATEGIES,
    normalize_chunk_strategy,
    select_chunk_strategy,
)
from langgraph_rag.context.selector import ContextSelector
from langgraph_rag.reranking import PassthroughReranker
from langgraph_rag.reranking.dashscope import DashScopeReranker
from langgraph_rag.retrieval.strategies import (
    BM25RetrievalStrategy,
    DenseVectorRetrievalStrategy,
    HybridRetrievalStrategy,
    MetadataFilterRetrievalStrategy,
    MultiQueryRetrievalStrategy,
    create_retrieval_strategy,
)
from langgraph_rag.retrieval.strategies.multi_query import expand_queries_rule_based
from langgraph_rag.retrieval.vectorstore.schema import VectorSearchResult
from langgraph_rag.runtime.config import RagRuntimeConfig
from langgraph_rag.verification import CitationVerifier


def test_chunk_strategy_selector_three() -> None:
    assert set(SELECTABLE_CHUNK_STRATEGIES) == {
        "recursive",
        "semantic",
        "parent_child",
    }
    for name in SELECTABLE_CHUNK_STRATEGIES:
        assert normalize_chunk_strategy(name) == name
        chunker = select_chunk_strategy(name)
        assert chunker is not None


def test_factory_names() -> None:
    retriever = MagicMock()
    dense = create_retrieval_strategy("dense", retriever=retriever)
    assert isinstance(dense, DenseVectorRetrievalStrategy)
    assert dense.name == "dense"

    with pytest.raises(ValueError, match="bm25 strategy 需要"):
        create_retrieval_strategy("bm25")
    with pytest.raises(ValueError, match="hybrid strategy 需要"):
        create_retrieval_strategy("hybrid")

    meta = create_retrieval_strategy(
        "metadata",
        retriever=retriever,
        filters={"doc_type": "guide"},
    )
    assert isinstance(meta, MetadataFilterRetrievalStrategy)
    assert meta.name == "metadata"
    assert meta.filters == {"doc_type": "guide"}

    mq = create_retrieval_strategy("multi_query", retriever=retriever)
    assert isinstance(mq, MultiQueryRetrievalStrategy)
    assert mq.name == "multi_query"


def test_factory_unknown() -> None:
    with pytest.raises(ValueError, match="未知 retrieval strategy"):
        create_retrieval_strategy("unknown")


@pytest.mark.asyncio
async def test_dense_with_mock_retriever() -> None:
    results = [VectorSearchResult(chunk_id="c1", score=0.9, content="body")]
    retriever = MagicMock()
    retriever.retrieve = AsyncMock(return_value=results)
    strategy = DenseVectorRetrievalStrategy(retriever)
    out = await strategy.retrieve(["q1"], top_k=3)
    assert out == results
    retriever.retrieve.assert_awaited_once_with("q1", top_k=3)


@pytest.mark.asyncio
async def test_metadata_filter() -> None:
    results = [
        VectorSearchResult(
            chunk_id="c1",
            score=0.9,
            content="a",
            metadata={"source": "docs", "lang": "en"},
        ),
        VectorSearchResult(
            chunk_id="c2",
            score=0.8,
            content="b",
            metadata={"source": "blog", "lang": "en"},
        ),
    ]
    retriever = MagicMock()
    retriever.retrieve = AsyncMock(return_value=results)
    strategy = DenseVectorRetrievalStrategy(retriever)
    out = await strategy.retrieve(
        ["hello"], top_k=5, filters={"source": "docs"}
    )
    assert [r.chunk_id for r in out] == ["c1"]

    wrapped = MetadataFilterRetrievalStrategy(
        DenseVectorRetrievalStrategy(retriever),
        filters={"source": "blog"},
    )
    out2 = await wrapped.retrieve(["hello"], top_k=5)
    assert [r.chunk_id for r in out2] == ["c2"]


@pytest.mark.asyncio
async def test_multi_query_merge_dedupe() -> None:
    expanded = expand_queries_rule_based("What is checkpoint in LangGraph")
    assert expanded[0] == "What is checkpoint in LangGraph"
    assert any("LangGraph" in q or "checkpoint" in q.lower() for q in expanded)
    assert any("concept" in q.lower() for q in expanded)

    async def fake_retrieve(queries, top_k, filters=None):
        q = queries[0]
        if "concept" in q.lower():
            return [
                VectorSearchResult(chunk_id="c2", score=0.7, content="concept"),
                VectorSearchResult(chunk_id="c1", score=0.95, content="better"),
            ]
        return [
            VectorSearchResult(chunk_id="c1", score=0.8, content="hit"),
            VectorSearchResult(chunk_id="c3", score=0.6, content="other"),
        ]

    inner = MagicMock()
    inner.name = "dense"
    inner.retrieve = AsyncMock(side_effect=fake_retrieve)
    strategy = MultiQueryRetrievalStrategy(inner)
    out = await strategy.retrieve(
        ["What is checkpoint in LangGraph"], top_k=3
    )
    ids = [r.chunk_id for r in out]
    assert ids[0] == "c1"  # 最高分保留
    assert len(ids) == len(set(ids))
    assert float(out[0].score) >= float(out[-1].score)


@pytest.mark.asyncio
async def test_reranker_interface() -> None:
    docs = [
        VectorSearchResult(chunk_id="a", score=0.1, content="low"),
        VectorSearchResult(chunk_id="b", score=0.2, content="high"),
    ]
    passthrough = await PassthroughReranker().rerank("q", docs)
    assert [d.chunk_id for d in passthrough] == ["a", "b"]

    async def transport(query: str, texts: list[str]) -> list[float]:
        assert query == "q"
        return [0.1, 0.9]

    rr = DashScopeReranker(api_key="x", transport=transport)
    ranked = await rr.rerank("q", docs)
    assert [d.chunk_id for d in ranked] == ["b", "a"]
    assert float(ranked[0].score) == 0.9


def test_context_selector() -> None:
    items = [
        ContextItem(
            id="1",
            type=ContextItemType.RETRIEVAL,
            content="aaa",
            priority=10,
            metadata={"score": 0.5},
        ),
        ContextItem(
            id="2",
            type=ContextItemType.RETRIEVAL,
            content="aaa",
            priority=20,
            metadata={"score": 0.9},
        ),
        ContextItem(
            id="3",
            type=ContextItemType.RETRIEVAL,
            content="bbbbbbbbbb",
            priority=5,
            metadata={"score": 0.8},
        ),
    ]
    selected = ContextSelector(max_chars=12).select(items)
    contents = [i.content for i in selected]
    assert contents[0] == "aaa"  # 高分去重
    assert "bbbbbbbbbb" in contents or len("".join(contents)) <= 12


def test_citation_verifier() -> None:
    items = [
        ContextItem(
            id="1",
            type=ContextItemType.RETRIEVAL,
            content="LangGraph checkpoint stores graph state.",
            priority=100,
        )
    ]
    v = CitationVerifier()
    ok = v.verify("checkpoint stores graph state", items)
    assert ok["verified"] is True
    assert ok["confidence"] > 0.2
    assert "reason" in ok

    bad = v.verify("completely unrelated astronomy topic", items)
    assert bad["verified"] is False
    empty = v.verify("", items)
    assert empty["verified"] is False
    assert empty["reason"] == "empty_answer"


@pytest.mark.asyncio
async def test_bm25_empty_corpus() -> None:
    out = await BM25RetrievalStrategy(documents=[]).retrieve(["q"], top_k=5)
    assert out == []


@pytest.mark.asyncio
async def test_hybrid_requires_backends() -> None:
    with pytest.raises(TypeError):
        HybridRetrievalStrategy()  # type: ignore[call-arg]


@pytest.mark.asyncio
async def test_workflow_inject_mock_strategy() -> None:
    results = [
        VectorSearchResult(chunk_id="c1", score=0.9, content="chunk text"),
    ]
    strategy = MagicMock()
    strategy.name = "dense"
    strategy.retrieve = AsyncMock(return_value=results)

    retriever = MagicMock()
    model_router = MagicMock()
    model_router.achat = AsyncMock(
        return_value=ChatResult(
            message=ChatMessage(role=Role.ASSISTANT, content="ok"),
            model="mock",
            usage={},
            raw={},
        )
    )
    collector = TraceCollector()
    collector.start_trace("What is checkpoint?")
    graph = build_rag_graph(
        retriever=retriever,
        model_router=model_router,
        model_alias="chat.mock",
        top_k=3,
        retrieval_strategy=strategy,
        trace_collector=collector,
        pipeline_metadata={
            "chunk_strategy": "recursive",
            "retrieval_method": "dense",
            "reranker": "passthrough",
        },
    )
    out = await graph.ainvoke({"query": "What is checkpoint?"})
    assert out.get("answer")
    strategy.retrieve.assert_awaited()
    retriever.retrieve.assert_not_called()

    record = collector.end_trace()
    retrieval_spans = [s for s in record.spans if s.name == "retrieval"]
    assert len(retrieval_spans) == 1
    assert retrieval_spans[0].metadata.get("strategy") == "dense"
    assert retrieval_spans[0].metadata.get("chunk_strategy") == "recursive"


def test_config_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_RETRIEVAL_STRATEGY", "metadata")
    monkeypatch.setenv("RAG_CHUNK_STRATEGY", "semantic")
    monkeypatch.setenv("RAG_RERANKER", "dashscope")
    cfg = RagRuntimeConfig.from_env()
    assert cfg.retrieval_strategy == "metadata"
    assert cfg.chunk_strategy == "semantic"
    assert cfg.reranker == "dashscope"
