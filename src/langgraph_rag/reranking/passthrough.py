"""透传 Reranker（无模型）。"""

from __future__ import annotations

from typing import Any

from langgraph_rag.reranking.base import Reranker


class PassthroughReranker(Reranker):
    """保持检索顺序不变。"""

    @property
    def name(self) -> str:
        return "passthrough"

    async def rerank(self, query: str, documents: list[Any]) -> list[Any]:
        return list(documents or [])
