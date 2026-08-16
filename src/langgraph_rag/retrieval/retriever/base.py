"""Retriever 抽象接口。

检索组合层：根据用户 query 返回相关知识片段。
不负责 prompt / LLM / context assembly / rerank。
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from langgraph_rag.retrieval.vectorstore.schema import VectorSearchResult


class BaseRetriever(ABC):
    """在线检索统一接口。"""

    @abstractmethod
    async def retrieve(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[VectorSearchResult]:
        """根据用户 query 返回相关知识片段。

        不负责：
        - prompt
        - LLM
        - context assembly
        - rerank
        """
        raise NotImplementedError
