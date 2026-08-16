"""Vector Store 抽象接口。

存储层维护 Chunk 与 EmbeddingRecord 的对应关系；
不负责 query embedding、chunker 或 Agent 编排。
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from langgraph_rag.retrieval.embedding.schema import EmbeddingRecord
from langgraph_rag.retrieval.schema import Chunk
from langgraph_rag.retrieval.vectorstore.schema import VectorSearchResult


class BaseVectorStore(ABC):
    """向量库统一接口（upsert / search / delete）。"""

    @abstractmethod
    async def upsert(
        self,
        chunks: list[Chunk],
        embeddings: list[EmbeddingRecord],
    ) -> None:
        """写入或更新 chunk 向量；chunks 与 embeddings 必须按 chunk_id 可配对。"""
        raise NotImplementedError

    @abstractmethod
    async def search(
        self,
        vector: list[float],
        top_k: int = 5,
    ) -> list[VectorSearchResult]:
        """按查询向量检索 top_k 条结果。"""
        raise NotImplementedError

    @abstractmethod
    async def delete(self, chunk_ids: list[str]) -> None:
        """按 Chunk.id 列表删除对应 points。"""
        raise NotImplementedError
