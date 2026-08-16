"""Hybrid：Dense + BM25，经 RRF 融合。"""

from __future__ import annotations

from typing import Any

from langgraph_rag.retrieval.strategies.base import RetrievalStrategy
from langgraph_rag.retrieval.strategies.metadata_filter import apply_metadata_filters
from langgraph_rag.retrieval.vectorstore.schema import VectorSearchResult

DEFAULT_RRF_K = 60


def reciprocal_rank_fusion(
    result_lists: list[list[VectorSearchResult]],
    *,
    k: int = DEFAULT_RRF_K,
    top_k: int = 5,
) -> list[VectorSearchResult]:
    """RRF：score = Σ 1/(k + rank)；保留最高原文档内容。"""
    scores: dict[str, float] = {}
    docs: dict[str, VectorSearchResult] = {}
    for results in result_lists:
        for rank, hit in enumerate(results, start=1):
            cid = hit.chunk_id
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            prev = docs.get(cid)
            if prev is None or float(hit.score) > float(prev.score):
                docs[cid] = hit

    ordered = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    out: list[VectorSearchResult] = []
    for cid, rrf_score in ordered[:top_k]:
        base = docs[cid]
        out.append(
            base.model_copy(
                update={
                    "score": float(rrf_score),
                    "metadata": {
                        **dict(base.metadata or {}),
                        "rrf_score": float(rrf_score),
                    },
                }
            )
        )
    return out


class HybridRetrievalStrategy(RetrievalStrategy):
    """Dense + keyword(BM25) → RRF。"""

    def __init__(
        self,
        *,
        dense: RetrievalStrategy,
        keyword: RetrievalStrategy,
        rrf_k: int = DEFAULT_RRF_K,
    ) -> None:
        self._dense = dense
        self._keyword = keyword
        self._rrf_k = int(rrf_k)

    @property
    def name(self) -> str:
        return "hybrid"

    async def retrieve(
        self,
        queries: list[str],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[VectorSearchResult]:
        fetch_k = max(top_k * 2, top_k)
        dense_hits = await self._dense.retrieve(
            queries, top_k=fetch_k, filters=None
        )
        kw_hits = await self._keyword.retrieve(
            queries, top_k=fetch_k, filters=None
        )
        fused = reciprocal_rank_fusion(
            [dense_hits, kw_hits],
            k=self._rrf_k,
            top_k=max(top_k * 3, top_k) if filters else top_k,
        )
        return apply_metadata_filters(fused, filters)[:top_k]
