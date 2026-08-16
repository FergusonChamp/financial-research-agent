"""稠密向量检索策略（包装 VectorRetriever）。"""

from __future__ import annotations

from typing import Any

from langgraph_rag.retrieval.retriever.vector import VectorRetriever
from langgraph_rag.retrieval.strategies.base import RetrievalStrategy
from langgraph_rag.retrieval.strategies.metadata_filter import apply_metadata_filters
from langgraph_rag.retrieval.vectorstore.schema import VectorSearchResult


class DenseVectorRetrievalStrategy(RetrievalStrategy):
    """稠密向量检索；支持可选 metadata 后过滤（不改 Retriever）。"""

    def __init__(self, retriever: VectorRetriever) -> None:
        self._retriever = retriever

    @property
    def name(self) -> str:
        return "dense"

    async def retrieve(
        self,
        queries: list[str],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[VectorSearchResult]:
        cleaned = [str(q).strip() for q in queries if q and str(q).strip()]
        if not cleaned:
            raise ValueError("检索 queries 不能为空")

        # 有 filter 时多取候选再过滤
        fetch_k = top_k if not filters else max(top_k * 5, top_k)

        if len(cleaned) == 1:
            hits = await self._retriever.retrieve(cleaned[0], top_k=fetch_k)
            return apply_metadata_filters(hits, filters)[:top_k]

        merged: list[VectorSearchResult] = []
        seen: set[str] = set()
        for q in cleaned:
            hits = await self._retriever.retrieve(q, top_k=fetch_k)
            hits = apply_metadata_filters(hits, filters)
            for hit in hits:
                if hit.chunk_id in seen:
                    continue
                seen.add(hit.chunk_id)
                merged.append(hit)
                if len(merged) >= top_k:
                    return merged[:top_k]
        return merged[:top_k]
