"""VectorStore 单元测试（mock Qdrant client，不连真实服务）。"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from langgraph_rag.retrieval.embedding.schema import EmbeddingRecord
from langgraph_rag.retrieval.schema import CHUNKER_RECURSIVE, Chunk
from langgraph_rag.retrieval.vectorstore import (
    BaseVectorStore,
    QdrantVectorStore,
    VectorSearchResult,
    chunk_id_to_point_id,
)


def _chunk(cid: str, content: str = "body") -> Chunk:
    return Chunk(
        id=cid,
        document_id="doc",
        content=content,
        chunk_index=0 if cid.endswith("1") else 1,
        chunk_size=len(content),
        source_path="concepts/sample.md",
        section_title="Sample",
        chunker_type=CHUNKER_RECURSIVE,
        start_char=0,
        end_char=len(content),
    )


def _emb(cid: str, vector: list[float] | None = None) -> EmbeddingRecord:
    vec = vector or [0.1, 0.2, 0.3]
    return EmbeddingRecord(
        chunk_id=cid,
        vector=vec,
        model_name="fake",
        dimension=len(vec),
    )


def test_base_vector_store_cannot_instantiate() -> None:
    with pytest.raises(TypeError):
        BaseVectorStore()  # type: ignore[abstract]


@pytest.mark.asyncio
async def test_upsert_builds_points_with_uuid5_and_payload() -> None:
    client = MagicMock()
    client.get_collections.return_value = SimpleNamespace(collections=[])
    store = QdrantVectorStore(vector_size=3, client=client)

    chunks = [_chunk("c1", "alpha"), _chunk("c2", "beta")]
    embeddings = [_emb("c1"), _emb("c2")]
    await store.upsert(chunks, embeddings)

    client.upsert.assert_called_once()
    kwargs = client.upsert.call_args.kwargs
    assert kwargs["collection_name"] == "langgraph_rag_chunks"
    points = kwargs["points"]
    assert len(points) == 2

    by_id = {str(p.id): p for p in points}
    assert chunk_id_to_point_id("c1") in by_id
    assert chunk_id_to_point_id("c2") in by_id
    p1 = by_id[chunk_id_to_point_id("c1")]
    assert p1.payload["chunk_id"] == "c1"
    assert p1.payload["content"] == "alpha"
    assert p1.payload["source_path"] == "concepts/sample.md"
    assert p1.vector == [0.1, 0.2, 0.3]


@pytest.mark.asyncio
async def test_upsert_rejects_count_mismatch() -> None:
    store = QdrantVectorStore(vector_size=3, client=MagicMock())
    with pytest.raises(ValueError, match="数量"):
        await store.upsert([_chunk("c1"), _chunk("c2")], [_emb("c1")])


@pytest.mark.asyncio
async def test_upsert_rejects_missing_chunk_id() -> None:
    store = QdrantVectorStore(vector_size=3, client=MagicMock())
    with pytest.raises(ValueError, match="不存在"):
        await store.upsert([_chunk("c1")], [_emb("c9")])


@pytest.mark.asyncio
async def test_search_maps_to_vector_search_result() -> None:
    client = MagicMock()
    client.get_collections.return_value = SimpleNamespace(
        collections=[SimpleNamespace(name="langgraph_rag_chunks")]
    )
    client.search.return_value = [
        SimpleNamespace(
            id=chunk_id_to_point_id("c1"),
            score=0.91,
            payload={
                "chunk_id": "c1",
                "content": "alpha",
                "source_path": "a.md",
                "section_title": "S",
                "chunk_index": 0,
            },
        ),
        SimpleNamespace(
            id=chunk_id_to_point_id("c2"),
            score=0.77,
            payload={
                "chunk_id": "c2",
                "content": "beta",
                "source_path": "b.md",
                "section_title": None,
                "chunk_index": 1,
            },
        ),
    ]
    store = QdrantVectorStore(vector_size=3, client=client)
    results = await store.search([0.1, 0.2, 0.3], top_k=2)

    assert len(results) == 2
    assert all(isinstance(r, VectorSearchResult) for r in results)
    assert results[0].chunk_id == "c1"
    assert results[0].score == 0.91
    assert results[0].content == "alpha"
    assert results[0].metadata["source_path"] == "a.md"
    assert results[1].chunk_id == "c2"


@pytest.mark.asyncio
async def test_delete_uses_uuid5_point_ids() -> None:
    client = MagicMock()
    store = QdrantVectorStore(vector_size=3, client=client)
    await store.delete(["c1", "c2"])
    client.delete.assert_called_once()
    selector = client.delete.call_args.kwargs["points_selector"]
    assert set(selector.points) == {
        chunk_id_to_point_id("c1"),
        chunk_id_to_point_id("c2"),
    }


def test_recreate_collection_deletes_then_creates() -> None:
    """换模型时 recreate：先删后建，并重置 _ensured。"""
    client = MagicMock()
    client.get_collections.return_value = SimpleNamespace(
        collections=[SimpleNamespace(name="langgraph_rag_chunks")]
    )
    store = QdrantVectorStore(vector_size=3, client=client)
    store._ensured = True

    store.recreate_collection()

    client.delete_collection.assert_called_once_with(
        collection_name="langgraph_rag_chunks"
    )
    client.create_collection.assert_called_once()
    assert store._ensured is True
