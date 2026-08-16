"""EmbeddingIndexer / loaders 单元测试（FakeEmbedder + Mock store）。"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from langgraph_rag.indexing import EmbeddingIndexer, load_chunks_json
from langgraph_rag.retrieval.embedding.fake import FakeEmbedder
from langgraph_rag.retrieval.schema import (
    CHUNKER_RECURSIVE,
    Chunk,
)


def _chunk(cid: str, content: str) -> Chunk:
    return Chunk(
        id=cid,
        document_id="doc",
        content=content,
        chunk_index=0,
        chunk_size=len(content),
        source_path="a.md",
        section_title="s",
        chunker_type=CHUNKER_RECURSIVE,
    )


@pytest.mark.asyncio
async def test_index_chunks_calls_embed_and_upsert() -> None:
    chunks = [_chunk("c1", "hello"), _chunk("c2", "world")]
    embedder = FakeEmbedder(dimension=8)
    store = MagicMock()
    store.upsert = AsyncMock()

    await EmbeddingIndexer(embedder, store).index_chunks(chunks)

    store.upsert.assert_awaited_once()
    got_chunks, got_embs = store.upsert.await_args.args
    assert got_chunks == chunks
    assert [e.chunk_id for e in got_embs] == ["c1", "c2"]
    assert all(e.dimension == 8 for e in got_embs)
    assert all(len(e.vector) == 8 for e in got_embs)


@pytest.mark.asyncio
async def test_empty_chunks_skips_embed() -> None:
    embedder = MagicMock()
    embedder.embed = AsyncMock()
    store = MagicMock()
    store.upsert = AsyncMock()

    await EmbeddingIndexer(embedder, store).index_chunks([])

    embedder.embed.assert_not_awaited()
    store.upsert.assert_not_awaited()


@pytest.mark.asyncio
async def test_vector_count_mismatch_raises() -> None:
    chunks = [_chunk("a", "x"), _chunk("b", "y")]
    embedder = MagicMock()
    embedder.dimension = 4
    embedder.model_name = "mock"
    embedder.embed = AsyncMock(return_value=[[0.1, 0.2, 0.3, 0.4]])
    store = MagicMock()
    store.upsert = AsyncMock()

    with pytest.raises(ValueError, match="embedding 数量"):
        await EmbeddingIndexer(embedder, store).index_chunks(chunks)

    store.upsert.assert_not_awaited()


def test_load_chunks_json(tmp_path: Path) -> None:
    payload = [
        {
            "id": "doc::0",
            "document_id": "doc",
            "content": "body",
            "chunk_index": 0,
            "chunk_size": 4,
            "source_path": "a.md",
            "section_title": "t",
            "chunker_type": "recursive",
        }
    ]
    path = tmp_path / "doc_chunks.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    chunks = load_chunks_json(path)
    assert len(chunks) == 1
    assert chunks[0].id == "doc::0"
    assert chunks[0].content == "body"
