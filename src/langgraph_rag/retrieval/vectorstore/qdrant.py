"""Qdrant VectorStore 适配器。

Point id 使用 uuid5(chunk_id)，因 Qdrant 不支持随意字符串 id；
原始 chunk_id 写入 payload，保证检索可回链到 Chunk。
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import Any

from langgraph_rag.retrieval.embedding.schema import EmbeddingRecord
from langgraph_rag.retrieval.schema import Chunk
from langgraph_rag.retrieval.vectorstore.base import BaseVectorStore
from langgraph_rag.retrieval.vectorstore.schema import VectorSearchResult

DEFAULT_COLLECTION = "langgraph_rag_chunks"


def chunk_id_to_point_id(chunk_id: str) -> str:
    """将 Chunk.id 映射为稳定的 UUID 字符串（Qdrant Point id）。"""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def _load_qdrant_models() -> Any | None:
    """惰性加载 qdrant models；单测注入 client 时允许缺失依赖。"""
    try:
        from qdrant_client.http import models as qmodels

        return qmodels
    except ImportError:
        try:
            from qdrant_client import models as qmodels

            return qmodels
        except ImportError:
            return None


def _make_point(*, point_id: str, vector: list[float], payload: dict[str, Any]) -> Any:
    qmodels = _load_qdrant_models()
    if qmodels is not None:
        return qmodels.PointStruct(id=point_id, vector=vector, payload=payload)
    return SimpleNamespace(id=point_id, vector=vector, payload=payload)


def _make_point_ids_selector(point_ids: list[str]) -> Any:
    qmodels = _load_qdrant_models()
    if qmodels is not None:
        return qmodels.PointIdsList(points=point_ids)
    return SimpleNamespace(points=point_ids)

def pair_chunks_and_embeddings(
    chunks: list[Chunk],
    embeddings: list[EmbeddingRecord],
) -> list[tuple[Chunk, EmbeddingRecord]]:
    """按 chunk_id 配对；数量或 id 不一致时抛出 ValueError。"""
    if len(chunks) != len(embeddings):
        raise ValueError(
            f"chunks 数量 ({len(chunks)}) 与 embeddings 数量 "
            f"({len(embeddings)}) 必须相等"
        )
    by_id = {c.id: c for c in chunks}
    if len(by_id) != len(chunks):
        raise ValueError("chunks 列表存在重复 id")

    pairs: list[tuple[Chunk, EmbeddingRecord]] = []
    seen: set[str] = set()
    for emb in embeddings:
        chunk = by_id.get(emb.chunk_id)
        if chunk is None:
            raise ValueError(
                f"EmbeddingRecord.chunk_id={emb.chunk_id!r} 在 chunks 中不存在"
            )
        if emb.chunk_id in seen:
            raise ValueError(f"重复的 EmbeddingRecord.chunk_id={emb.chunk_id!r}")
        seen.add(emb.chunk_id)
        pairs.append((chunk, emb))

    if seen != set(by_id):
        missing = set(by_id) - seen
        raise ValueError(f"以下 Chunk 缺少对应 EmbeddingRecord: {sorted(missing)}")
    return pairs


class QdrantVectorStore(BaseVectorStore):
    """基于官方 qdrant-client 的异步封装（内部可调用同步 client）。"""

    def __init__(
        self,
        *,
        collection: str = DEFAULT_COLLECTION,
        url: str = "http://localhost:6333",
        api_key: str | None = None,
        vector_size: int,
        client: Any | None = None,
    ) -> None:
        if vector_size <= 0:
            raise ValueError("vector_size 必须为正整数")
        self.collection = collection
        self.url = url
        self.api_key = api_key
        self.vector_size = vector_size
        self._client = client
        self._ensured = False

    @property
    def dimension(self) -> int:
        """向量维度（与 vector_size 相同），供 Retriever 做 query/index 维数校验。"""
        return self.vector_size

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from qdrant_client import QdrantClient
        except ImportError as exc:
            raise ImportError(
                "请安装 qdrant-client（例如 pip install 'agent-base[retrieval]'）"
            ) from exc
        self._client = QdrantClient(url=self.url, api_key=self.api_key)
        return self._client

    def _create_collection(self, client: Any) -> None:
        """按当前 vector_size 创建 collection（调用方须保证不存在同名）。"""
        qmodels = _load_qdrant_models()
        if qmodels is None:
            vectors_config: Any = SimpleNamespace(
                size=self.vector_size,
                distance="Cosine",
            )
        else:
            vectors_config = qmodels.VectorParams(
                size=self.vector_size,
                distance=qmodels.Distance.COSINE,
            )
        client.create_collection(
            collection_name=self.collection,
            vectors_config=vectors_config,
        )

    def _ensure_collection(self, client: Any) -> None:
        """collection 不存在则创建（最小可用性，非 migration 工具）。"""
        if self._ensured:
            return

        names: set[str] = set()
        if hasattr(client, "get_collections"):
            cols = client.get_collections()
            collections = getattr(cols, "collections", cols) or []
            for item in collections:
                name = getattr(item, "name", None)
                if name:
                    names.add(str(name))

        if self.collection not in names and hasattr(client, "create_collection"):
            self._create_collection(client)
        self._ensured = True

    def recreate_collection(self) -> None:
        """删除同名 collection（若存在）并按当前 vector_size 重建。

        换 embedding 模型后必须调用，避免不同向量空间混用。
        """
        client = self._ensure_client()
        names: set[str] = set()
        if hasattr(client, "get_collections"):
            cols = client.get_collections()
            collections = getattr(cols, "collections", cols) or []
            for item in collections:
                name = getattr(item, "name", None)
                if name:
                    names.add(str(name))

        if self.collection in names and hasattr(client, "delete_collection"):
            client.delete_collection(collection_name=self.collection)

        self._create_collection(client)
        self._ensured = True

    @staticmethod
    def _payload_from_chunk(chunk: Chunk) -> dict[str, Any]:
        """写入约定精简字段；保留 parent / chunk_strategy 供过滤与追溯。"""
        meta = dict(chunk.metadata or {})
        payload: dict[str, Any] = {
            "chunk_id": chunk.id,
            "content": chunk.content,
            "source_path": chunk.source_path,
            "section_title": chunk.section_title,
            "chunk_index": chunk.chunk_index,
            "chunker_type": chunk.chunker_type,
        }
        strategy = meta.get("chunk_strategy") or chunk.chunker_type
        if strategy:
            payload["chunk_strategy"] = strategy
        if chunk.parent_id:
            payload["parent_id"] = chunk.parent_id
        parent_content = meta.get("parent_content")
        if isinstance(parent_content, str) and parent_content:
            payload["parent_content"] = parent_content
        return payload

    async def upsert(
        self,
        chunks: list[Chunk],
        embeddings: list[EmbeddingRecord],
    ) -> None:
        pairs = pair_chunks_and_embeddings(chunks, embeddings)
        if not pairs:
            return

        client = self._ensure_client()
        self._ensure_collection(client)

        points = []
        for chunk, emb in pairs:
            if emb.dimension != self.vector_size:
                raise ValueError(
                    f"EmbeddingRecord.dimension ({emb.dimension}) "
                    f"与 store.vector_size ({self.vector_size}) 不一致"
                )
            if len(emb.vector) != self.vector_size:
                raise ValueError(
                    f"向量长度 {len(emb.vector)} 与 vector_size "
                    f"{self.vector_size} 不一致"
                )
            points.append(
                _make_point(
                    point_id=chunk_id_to_point_id(chunk.id),
                    vector=list(emb.vector),
                    payload=self._payload_from_chunk(chunk),
                )
            )

        client.upsert(collection_name=self.collection, points=points)

    async def search(
        self,
        vector: list[float],
        top_k: int = 5,
    ) -> list[VectorSearchResult]:
        if top_k <= 0:
            raise ValueError("top_k 必须为正整数")
        if len(vector) != self.vector_size:
            raise ValueError(
                f"查询向量维数 {len(vector)} 与 vector_size "
                f"{self.vector_size} 不一致"
            )

        client = self._ensure_client()
        self._ensure_collection(client)

        kwargs: dict[str, Any] = {
            "collection_name": self.collection,
            "query_vector": vector,
            "limit": top_k,
            "with_payload": True,
        }
        if hasattr(client, "search"):
            points = client.search(**kwargs)
        else:
            response = client.query_points(
                collection_name=self.collection,
                query=vector,
                limit=top_k,
                with_payload=True,
            )
            points = response.points

        results: list[VectorSearchResult] = []
        for point in points:
            payload = dict(getattr(point, "payload", None) or {})
            chunk_id = str(payload.get("chunk_id") or "")
            content = payload.get("content")
            metadata = {
                k: v
                for k, v in payload.items()
                if k not in {"chunk_id", "content"}
            }
            results.append(
                VectorSearchResult(
                    chunk_id=chunk_id,
                    score=float(getattr(point, "score", 0.0) or 0.0),
                    content=str(content) if content is not None else None,
                    metadata=metadata,
                )
            )
        return results

    async def delete(self, chunk_ids: list[str]) -> None:
        if not chunk_ids:
            return
        client = self._ensure_client()
        point_ids = [chunk_id_to_point_id(cid) for cid in chunk_ids]
        client.delete(
            collection_name=self.collection,
            points_selector=_make_point_ids_selector(point_ids),
        )
