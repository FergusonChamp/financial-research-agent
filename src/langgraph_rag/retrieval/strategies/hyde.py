"""HyDE：生成假设文档 → 用其 embedding 做 dense 检索。"""

from __future__ import annotations

from typing import Any

from agent_base.llm.router import ModelRouter
from agent_base.llm.types import ChatMessage, Role
from langgraph_rag.retrieval.retriever.vector import VectorRetriever
from langgraph_rag.retrieval.strategies.base import RetrievalStrategy
from langgraph_rag.retrieval.strategies.metadata_filter import apply_metadata_filters
from langgraph_rag.retrieval.vectorstore.schema import VectorSearchResult

_HYDE_SYSTEM = (
    "Write a short technical paragraph (3-6 sentences) that would answer the "
    "user question as if it were an excerpt from documentation. "
    "Do not mention that this is hypothetical."
)


class HyDERetrievalStrategy(RetrievalStrategy):
    """Hypothetical Document Embeddings over VectorRetriever。"""

    def __init__(
        self,
        retriever: VectorRetriever,
        model_router: ModelRouter,
        *,
        model_alias: str = "chat.deepseek",
    ) -> None:
        self._retriever = retriever
        self._router = model_router
        self._alias = model_alias

    @property
    def name(self) -> str:
        return "hyde"

    async def _hypothetical(self, query: str) -> str:
        try:
            result = await self._router.achat(
                self._alias,
                [
                    ChatMessage(role=Role.SYSTEM, content=_HYDE_SYSTEM),
                    ChatMessage(role=Role.USER, content=query),
                ],
            )
            text = (result.message.content or "").strip()
            return text or query
        except Exception:  # noqa: BLE001
            return query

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
        merged: dict[str, VectorSearchResult] = {}
        query_count = len(cleaned)
        for query in cleaned:
            hypo = await self._hypothetical(query)
            hits = await self._retriever.retrieve(hypo, top_k=fetch_k)
            for hit in apply_metadata_filters(hits, filters):
                current = merged.get(hit.chunk_id)
                if current is None or hit.score > current.score:
                    metadata = dict(hit.metadata)
                    metadata["hyde_queries_count"] = query_count
                    merged[hit.chunk_id] = hit.model_copy(
                        update={"metadata": metadata}
                    )
        return sorted(merged.values(), key=lambda hit: hit.score, reverse=True)[
            :top_k
        ]
