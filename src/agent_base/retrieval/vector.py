"""向量检索历史桩：请改用 QdrantVectorRetriever。"""

from __future__ import annotations

from typing import Any

from agent_base.agent_core.context import RunContext
from agent_base.retrieval.base import DocumentHit, NoOpRetriever


class VectorRetriever(NoOpRetriever):
    """
    历史 NoOp 桩（行为保持空结果，避免静默破坏）。

    生产请使用 `QdrantVectorRetriever`（需 `agent-base[retrieval]`）。
    """

    def __init__(self, *, collection: str = "default", url: str | None = None) -> None:
        self.collection = collection
        self.url = url

    async def aretrieve(
        self,
        query: str,
        ctx: RunContext,
        *,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[DocumentHit]:
        return await super().aretrieve(query, ctx, top_k=top_k, filters=filters)
