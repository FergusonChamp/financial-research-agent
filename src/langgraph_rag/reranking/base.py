"""Reranker 抽象基类。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class Reranker(ABC):
    """对检索结果重排；documents 为 VectorSearchResult 列表。"""

    @property
    def name(self) -> str:
        return self.__class__.__name__

    @abstractmethod
    async def rerank(self, query: str, documents: list[Any]) -> list[Any]:
        ...
