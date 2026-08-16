"""检索策略抽象基类。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from langgraph_rag.retrieval.vectorstore.schema import VectorSearchResult


class RetrievalStrategy(ABC):
    """多 query 检索策略接口；不绑定具体向量库实现。"""

    @property
    @abstractmethod
    def name(self) -> str:
        """策略标识，写入 trace metadata。"""

    @abstractmethod
    async def retrieve(
        self,
        queries: list[str],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[VectorSearchResult]:
        ...
