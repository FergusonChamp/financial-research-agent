"""基于向量库的 Retriever：query embed + vector search。

通过依赖注入组合 BaseEmbedder 与 BaseVectorStore，
不内部创建具体 embedding / Qdrant 客户端。
"""

from __future__ import annotations

from langgraph_rag.retrieval.embedding.base import BaseEmbedder
from langgraph_rag.retrieval.retriever.base import BaseRetriever
from langgraph_rag.retrieval.vectorstore.base import BaseVectorStore
from langgraph_rag.retrieval.vectorstore.schema import VectorSearchResult


class VectorRetriever(BaseRetriever):
    """向量检索器：将 query 向量化后调用 VectorStore.search。"""

    def __init__(
        self,
        embedder: BaseEmbedder,
        vectorstore: BaseVectorStore,
    ) -> None:
        store_dim = getattr(vectorstore, "dimension", None)
        if store_dim is not None and int(store_dim) != embedder.dimension:
            raise ValueError(
                f"embedder.dimension ({embedder.dimension}) 与 "
                f"vectorstore.dimension ({store_dim}) 不一致；"
                "查询与索引必须使用同维 embedding 模型"
            )
        self._embedder = embedder
        self._vectorstore = vectorstore

    async def retrieve(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[VectorSearchResult]:
        if not query or not query.strip():
            raise ValueError("query 不能为空")
        if top_k <= 0:
            raise ValueError("top_k 必须为正整数")

        vectors = await self._embedder.embed([query])
        if len(vectors) != 1:
            raise ValueError(
                f"embedder 应返回 1 条向量，实际 {len(vectors)} 条"
            )
        return await self._vectorstore.search(vectors[0], top_k=top_k)
