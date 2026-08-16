"""Retriever 单元测试（FakeEmbedder + Mock VectorStore，不连 Qdrant）。"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from langgraph_rag.retrieval.embedding.fake import FakeEmbedder
from langgraph_rag.retrieval.retriever import BaseRetriever, VectorRetriever
from langgraph_rag.retrieval.vectorstore.schema import VectorSearchResult


def test_base_retriever_cannot_instantiate() -> None:
    with pytest.raises(TypeError):
        BaseRetriever()  # type: ignore[abstract]


@pytest.mark.asyncio
async def test_vector_retriever_happy_path() -> None:
    """query -> embed([query]) -> search，结果透传。"""
    embedder = MagicMock()
    embedder.dimension = 2
    embedder.embed = AsyncMock(return_value=[[0.1, 0.2]])

    expected = [
        VectorSearchResult(chunk_id="c1", score=0.9, content="persistence"),
    ]
    store = MagicMock()
    store.dimension = 2
    store.search = AsyncMock(return_value=expected)

    retriever = VectorRetriever(embedder, store)
    results = await retriever.retrieve(
        "How does persistence work?",
        top_k=5,
    )

    assert results == expected
    embedder.embed.assert_awaited_once_with(["How does persistence work?"])
    store.search.assert_awaited_once_with([0.1, 0.2], top_k=5)


@pytest.mark.asyncio
async def test_vector_retriever_empty_results() -> None:
    embedder = MagicMock()
    embedder.dimension = 2
    embedder.embed = AsyncMock(return_value=[[0.0, 1.0]])

    store = MagicMock()
    store.dimension = 2
    store.search = AsyncMock(return_value=[])

    results = await VectorRetriever(embedder, store).retrieve("anything")
    assert results == []


def test_dimension_mismatch_raises() -> None:
    embedder = FakeEmbedder(dimension=1536)
    store = MagicMock()
    store.dimension = 1024
    with pytest.raises(ValueError, match="不一致"):
        VectorRetriever(embedder, store)


def test_dimension_unknown_on_store_skips_check() -> None:
    """vectorstore 无 dimension 属性时跳过校验。"""

    class StoreWithoutDim:
        async def search(
            self,
            vector: list[float],
            top_k: int = 5,
        ) -> list[VectorSearchResult]:
            return []

    embedder = FakeEmbedder(dimension=8)
    retriever = VectorRetriever(embedder, StoreWithoutDim())  # type: ignore[arg-type]
    assert retriever is not None


@pytest.mark.asyncio
async def test_empty_query_raises() -> None:
    embedder = FakeEmbedder(dimension=8)
    store = MagicMock()
    store.dimension = 8
    store.search = AsyncMock(return_value=[])
    retriever = VectorRetriever(embedder, store)
    with pytest.raises(ValueError, match="query"):
        await retriever.retrieve("   ")
