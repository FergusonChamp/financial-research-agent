"""长期记忆 adapter：Embedder + VectorStore（业务侧，不改 agent_base）。"""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from agent_base.memory.long_term import MemoryRecord
from langgraph_rag.retrieval.embedding.base import BaseEmbedder
from langgraph_rag.retrieval.embedding.schema import EmbeddingRecord
from langgraph_rag.retrieval.schema import Chunk
from langgraph_rag.retrieval.vectorstore.base import BaseVectorStore


class InMemoryVectorStore(BaseVectorStore):
    """单测用进程内向量库（余弦相似度）。"""

    def __init__(self) -> None:
        self._rows: dict[str, tuple[Chunk, list[float]]] = {}

    async def upsert(
        self,
        chunks: list[Chunk],
        embeddings: list[EmbeddingRecord],
    ) -> None:
        by_id = {e.chunk_id: e.vector for e in embeddings}
        for chunk in chunks:
            vec = by_id.get(chunk.id)
            if vec is None:
                continue
            self._rows[chunk.id] = (chunk, list(vec))

    async def search(
        self,
        vector: list[float],
        top_k: int = 5,
    ) -> list[Any]:
        from langgraph_rag.retrieval.vectorstore.schema import VectorSearchResult

        scored: list[tuple[float, Chunk]] = []
        q = list(vector)
        qn = _norm(q) or 1.0
        for chunk, vec in self._rows.values():
            vn = _norm(vec) or 1.0
            score = sum(a * b for a, b in zip(q, vec, strict=False)) / (qn * vn)
            scored.append((score, chunk))
        scored.sort(key=lambda x: x[0], reverse=True)
        out: list[VectorSearchResult] = []
        for score, chunk in scored[:top_k]:
            out.append(
                VectorSearchResult(
                    chunk_id=chunk.id,
                    score=float(score),
                    content=chunk.content,
                    metadata=dict(chunk.metadata or {}),
                )
            )
        return out

    async def delete(self, chunk_ids: list[str]) -> None:
        for cid in chunk_ids:
            self._rows.pop(cid, None)


def _norm(vec: list[float]) -> float:
    return sum(x * x for x in vec) ** 0.5


class VectorLongTermMemory:
    """实现 LongTermMemory 协议；底层 Embedder + VectorStore。"""

    def __init__(
        self,
        embedder: BaseEmbedder,
        store: BaseVectorStore,
        *,
        chunker_type: str = "memory",
    ) -> None:
        self._embedder = embedder
        self._store = store
        self._chunker_type = chunker_type

    async def write(self, record: MemoryRecord, *, tenant_id: str) -> None:
        rid = record.id or str(uuid4())
        content = str(record.content or "").strip()
        if not content:
            return
        meta = dict(record.metadata or {})
        meta["tenant_id"] = tenant_id
        chunk = Chunk(
            id=rid,
            document_id=f"memory::{tenant_id}",
            content=content,
            chunk_index=0,
            chunk_size=len(content),
            source_path=f"memory/{tenant_id}",
            chunker_type=self._chunker_type,
            metadata=meta,
        )
        vectors = await self._embedder.embed([content])
        emb = EmbeddingRecord(
            chunk_id=rid,
            vector=vectors[0],
            model_name=self._embedder.model_name,
            dimension=self._embedder.dimension,
        )
        await self._store.upsert([chunk], [emb])

    async def search(
        self,
        query: str,
        *,
        tenant_id: str,
        top_k: int = 5,
    ) -> list[MemoryRecord]:
        q = (query or "").strip()
        if not q:
            return []
        vectors = await self._embedder.embed([q])
        hits = await self._store.search(vectors[0], top_k=max(top_k * 3, top_k))
        out: list[MemoryRecord] = []
        for hit in hits:
            meta = dict(hit.metadata or {})
            if meta.get("tenant_id") not in {None, tenant_id}:
                continue
            out.append(
                MemoryRecord(
                    id=hit.chunk_id,
                    content=str(hit.content or ""),
                    metadata=meta,
                    score=float(hit.score),
                )
            )
            if len(out) >= top_k:
                break
        return out
