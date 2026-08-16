"""进程内 BM25 检索策略（语料来自 chunk JSON）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langgraph_rag.retrieval.strategies.base import RetrievalStrategy
from langgraph_rag.retrieval.strategies.bm25_index import (
    BM25Document,
    BM25Index,
    documents_from_chunks,
)
from langgraph_rag.retrieval.strategies.metadata_filter import apply_metadata_filters
from langgraph_rag.retrieval.vectorstore.schema import VectorSearchResult


class BM25RetrievalStrategy(RetrievalStrategy):
    """对已加载语料做 BM25 检索；可选 metadata 后过滤。"""

    def __init__(
        self,
        documents: list[BM25Document] | None = None,
        *,
        index: BM25Index | None = None,
        chunks: list[Any] | None = None,
    ) -> None:
        if index is not None:
            self._index = index
        else:
            docs = list(documents or [])
            if chunks is not None:
                docs = documents_from_chunks(chunks)
            self._index = BM25Index(docs)

    @classmethod
    def from_chunks_dir(cls, directory: str | Path) -> BM25RetrievalStrategy:
        from langgraph_rag.indexing import load_chunks_dir

        chunks, _ = load_chunks_dir(directory)
        return cls(chunks=chunks)

    @property
    def name(self) -> str:
        return "bm25"

    @property
    def corpus_size(self) -> int:
        return self._index.size

    async def retrieve(
        self,
        queries: list[str],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[VectorSearchResult]:
        cleaned = [str(q).strip() for q in queries if q and str(q).strip()]
        if not cleaned:
            raise ValueError("检索 queries 不能为空")
        fetch_k = top_k if not filters else max(top_k * 5, top_k)

        best: dict[str, VectorSearchResult] = {}
        for q in cleaned:
            for doc, score in self._index.search(q, top_k=fetch_k):
                hit = VectorSearchResult(
                    chunk_id=doc.chunk_id,
                    score=float(score),
                    content=doc.content,
                    metadata=dict(doc.metadata),
                )
                prev = best.get(hit.chunk_id)
                if prev is None or float(hit.score) > float(prev.score):
                    best[hit.chunk_id] = hit

        ranked = sorted(best.values(), key=lambda r: float(r.score), reverse=True)
        return apply_metadata_filters(ranked, filters)[:top_k]
