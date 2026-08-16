"""按名称创建 RetrievalStrategy。"""

from __future__ import annotations

from typing import Any

from langgraph_rag.retrieval.retriever.vector import VectorRetriever
from langgraph_rag.retrieval.strategies.base import RetrievalStrategy
from langgraph_rag.retrieval.strategies.bm25 import BM25RetrievalStrategy
from langgraph_rag.retrieval.strategies.bm25_index import BM25Document, BM25Index
from langgraph_rag.retrieval.strategies.dense import DenseVectorRetrievalStrategy
from langgraph_rag.retrieval.strategies.hybrid import HybridRetrievalStrategy
from langgraph_rag.retrieval.strategies.metadata_filter import (
    MetadataFilterRetrievalStrategy,
)
from langgraph_rag.retrieval.strategies.multi_query import MultiQueryRetrievalStrategy

STRATEGY_NAMES = ("dense", "multi_query", "bm25", "hybrid", "metadata", "hyde")


def create_retrieval_strategy(
    name: str,
    *,
    retriever: VectorRetriever | None = None,
    filters: dict[str, Any] | None = None,
    dense: RetrievalStrategy | None = None,
    keyword: RetrievalStrategy | None = None,
    bm25_documents: list[BM25Document] | None = None,
    bm25_index: BM25Index | None = None,
    bm25_chunks: list[Any] | None = None,
    model_router: Any | None = None,
    model_alias: str = "chat.deepseek",
) -> RetrievalStrategy:
    """创建检索策略；默认 dense。"""
    key = (name or "dense").strip().lower().replace("-", "_")
    if key in {"metadata_filter", "metadata-filter"}:
        key = "metadata"
    if key in {"multiquery", "multi-query"}:
        key = "multi_query"

    if key == "dense":
        if retriever is None:
            raise ValueError("dense strategy 需要 retriever")
        return DenseVectorRetrievalStrategy(retriever)

    if key == "multi_query":
        inner = dense
        if inner is None:
            if retriever is None:
                raise ValueError("multi_query strategy 需要 retriever 或 dense")
            inner = DenseVectorRetrievalStrategy(retriever)
        return MultiQueryRetrievalStrategy(inner)

    if key == "bm25":
        if keyword is not None:
            return keyword
        if bm25_index is None and not bm25_documents and bm25_chunks is None:
            raise ValueError(
                "bm25 strategy 需要 bm25_documents / bm25_chunks / bm25_index"
            )
        return BM25RetrievalStrategy(
            documents=bm25_documents,
            index=bm25_index,
            chunks=bm25_chunks,
        )

    if key == "hybrid":
        dense_s = dense
        if dense_s is None:
            if retriever is None:
                raise ValueError("hybrid strategy 需要 retriever 或 dense")
            dense_s = DenseVectorRetrievalStrategy(retriever)
        kw = keyword
        if kw is None:
            if bm25_index is None and not bm25_documents and bm25_chunks is None:
                raise ValueError(
                    "hybrid strategy 需要 keyword 或 bm25_documents / bm25_chunks"
                )
            kw = BM25RetrievalStrategy(
                documents=bm25_documents,
                index=bm25_index,
                chunks=bm25_chunks,
            )
        return HybridRetrievalStrategy(dense=dense_s, keyword=kw)

    if key == "metadata":
        inner = dense
        if inner is None:
            if retriever is None:
                raise ValueError("metadata strategy 需要 retriever 或 dense")
            inner = DenseVectorRetrievalStrategy(retriever)
        return MetadataFilterRetrievalStrategy(inner, filters=filters)

    if key == "hyde":
        if retriever is None:
            raise ValueError("hyde strategy 需要 retriever")
        if model_router is None:
            raise ValueError("hyde strategy 需要 model_router")
        from langgraph_rag.retrieval.strategies.hyde import HyDERetrievalStrategy

        return HyDERetrievalStrategy(
            retriever, model_router, model_alias=model_alias
        )

    available = ", ".join(STRATEGY_NAMES)
    raise ValueError(f"未知 retrieval strategy: {name!r}；可用: {available}")
