"""检索器接口。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from agent_base.agent_core.context import RunContext

if TYPE_CHECKING:
    from agent_base.retrieval.types import Chunk


@dataclass
class DocumentHit:
    id: str
    content: str
    score: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_chunk(cls, chunk: Chunk, *, score: float = 0.0) -> DocumentHit:
        """从 Chunk 构造命中结果。"""
        meta = chunk.metadata.to_dict()
        meta["document_id"] = chunk.document_id
        meta["chunk_index"] = chunk.index
        return cls(id=chunk.id, content=chunk.content, score=score, metadata=meta)


@runtime_checkable
class Retriever(Protocol):
    async def aretrieve(
        self,
        query: str,
        ctx: RunContext,
        *,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[DocumentHit]:
        ...


class NoOpRetriever:
    """Phase 1 占位实现 — 返回空结果。"""

    async def aretrieve(
        self,
        query: str,
        ctx: RunContext,
        *,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[DocumentHit]:
        return []
