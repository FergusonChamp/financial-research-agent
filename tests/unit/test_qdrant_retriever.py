"""QdrantVectorRetriever mock 测试。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent_base.agent_core.context import RunContext
from agent_base.retrieval import QdrantVectorRetriever


class FakeQdrant:
    def search(self, **kwargs):
        return [
            SimpleNamespace(
                id="p1",
                score=0.91,
                payload={"content": "sample knowledge", "source": "a.md"},
            )
        ]


@pytest.mark.asyncio
async def test_qdrant_retriever_maps_hits() -> None:
    async def embed_fn(query: str) -> list[float]:
        return [0.1, 0.2]

    retriever = QdrantVectorRetriever(
        collection="docs",
        embed_fn=embed_fn,
        client=FakeQdrant(),
    )
    hits = await retriever.aretrieve("query", RunContext(tenant_id="t1"), top_k=3)
    assert len(hits) == 1
    assert hits[0].id == "p1"
    assert hits[0].content == "sample knowledge"
    assert hits[0].metadata["tenant_id"] == "t1"


@pytest.mark.asyncio
async def test_qdrant_requires_embed_fn() -> None:
    retriever = QdrantVectorRetriever(collection="docs", client=FakeQdrant())
    with pytest.raises(RuntimeError, match="embed_fn"):
        await retriever.aretrieve("q", RunContext())
