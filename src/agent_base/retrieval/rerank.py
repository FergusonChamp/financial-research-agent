"""重排序器接口。"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from agent_base.retrieval.base import DocumentHit


@runtime_checkable
class Reranker(Protocol):
    async def rerank(self, query: str, hits: list[DocumentHit]) -> list[DocumentHit]:
        ...


class NoOpReranker:
    async def rerank(self, query: str, hits: list[DocumentHit]) -> list[DocumentHit]:
        return hits
