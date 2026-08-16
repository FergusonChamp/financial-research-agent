"""混合检索接口（向量 + 关键词）— Phase 2+。"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from agent_base.agent_core.context import RunContext
from agent_base.retrieval.base import DocumentHit, Retriever


@runtime_checkable
class HybridRetriever(Protocol):
    async def aretrieve(
        self,
        query: str,
        ctx: RunContext,
        *,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[DocumentHit]:
        ...


class SimpleHybridRetriever:
    """合并两个检索器的朴素分数融合（占位实现）。"""

    def __init__(self, dense: Retriever, sparse: Retriever, *, alpha: float = 0.5) -> None:
        self.dense = dense
        self.sparse = sparse
        self.alpha = alpha

    async def aretrieve(
        self,
        query: str,
        ctx: RunContext,
        *,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[DocumentHit]:
        dense_hits = await self.dense.aretrieve(query, ctx, top_k=top_k, filters=filters)
        sparse_hits = await self.sparse.aretrieve(query, ctx, top_k=top_k, filters=filters)
        by_id: dict[str, DocumentHit] = {}
        for hit in dense_hits:
            by_id[hit.id] = DocumentHit(
                id=hit.id,
                content=hit.content,
                score=hit.score * self.alpha,
                metadata=hit.metadata,
            )
        for hit in sparse_hits:
            if hit.id in by_id:
                by_id[hit.id].score += hit.score * (1 - self.alpha)
            else:
                by_id[hit.id] = DocumentHit(
                    id=hit.id,
                    content=hit.content,
                    score=hit.score * (1 - self.alpha),
                    metadata=hit.metadata,
                )
        return sorted(by_id.values(), key=lambda h: h.score, reverse=True)[:top_k]
