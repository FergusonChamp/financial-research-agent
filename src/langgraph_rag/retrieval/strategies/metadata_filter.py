"""Metadata filter：对检索结果做简单等值过滤（不设计复杂 DSL）。"""

from __future__ import annotations

from typing import Any

from langgraph_rag.retrieval.strategies.base import RetrievalStrategy
from langgraph_rag.retrieval.vectorstore.schema import VectorSearchResult


def apply_metadata_filters(
    results: list[VectorSearchResult],
    filters: dict[str, Any] | None,
) -> list[VectorSearchResult]:
    """简单等值过滤：filters 中每个 key 须与 result.metadata 匹配。"""
    if not filters:
        return list(results)
    out: list[VectorSearchResult] = []
    for item in results:
        meta = item.metadata or {}
        if not isinstance(meta, dict):
            meta = {}
        ok = True
        for key, expected in filters.items():
            if meta.get(key) != expected:
                ok = False
                break
        if ok:
            out.append(item)
    return out


class MetadataFilterRetrievalStrategy(RetrievalStrategy):
    """包装内层策略；在结果侧应用简单 metadata 等值过滤。"""

    def __init__(
        self,
        inner: RetrievalStrategy,
        *,
        filters: dict[str, Any] | None = None,
    ) -> None:
        self._inner = inner
        self.filters: dict[str, Any] = dict(filters or {})

    @property
    def name(self) -> str:
        return "metadata"

    async def retrieve(
        self,
        queries: list[str],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[VectorSearchResult]:
        merged = dict(self.filters)
        if filters:
            merged.update(filters)
        # 向内层多取，再过滤截断
        fetch_k = max(top_k * 5, top_k) if merged else top_k
        raw = await self._inner.retrieve(queries, top_k=fetch_k, filters=None)
        return apply_metadata_filters(raw, merged or None)[:top_k]
