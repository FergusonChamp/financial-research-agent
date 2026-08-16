"""将 Chunk 列表经 Embedder 写入 VectorStore。"""

from __future__ import annotations

from langgraph_rag.retrieval.embedding.base import BaseEmbedder
from langgraph_rag.retrieval.embedding.schema import EmbeddingRecord
from langgraph_rag.retrieval.schema import Chunk
from langgraph_rag.retrieval.vectorstore.base import BaseVectorStore


class EmbeddingIndexer:
    """离线 embedding 索引：Chunk → EmbeddingRecord → VectorStore.upsert。"""

    def __init__(
        self,
        embedder: BaseEmbedder,
        vectorstore: BaseVectorStore,
    ) -> None:
        self._embedder = embedder
        self._vectorstore = vectorstore

    async def index_chunks(self, chunks: list[Chunk]) -> None:
        """对一批 Chunk 做 embed 并 upsert；空列表直接返回。"""
        if not chunks:
            return

        texts = [chunk.content for chunk in chunks]
        vectors = await self._embedder.embed(texts)
        if len(vectors) != len(chunks):
            raise ValueError(
                f"embedding 数量 ({len(vectors)}) 与 chunks 数量 "
                f"({len(chunks)}) 不一致"
            )

        embeddings = [
            EmbeddingRecord(
                chunk_id=chunk.id,
                vector=vector,
                model_name=self._embedder.model_name,
                dimension=self._embedder.dimension,
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        await self._vectorstore.upsert(chunks, embeddings)
