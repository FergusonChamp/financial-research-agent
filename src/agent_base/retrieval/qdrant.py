"""Qdrant 向量检索实现（仅 aretrieve；索引写入由业务仓负责）。"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from agent_base.agent_core.context import RunContext
from agent_base.retrieval.base import DocumentHit


class QdrantVectorRetriever:
    """
    可实例化的 Qdrant 检索器。

    - 依赖：`pip install agent-base[retrieval]`
    - 仅实现 `aretrieve`；collection 写入 / upsert 由业务仓负责
    - `embed_fn`：异步可调用，签名 `(query: str) -> list[float]`，通常包装 `ModelRouter.aembed`
    """

    def __init__(
        self,
        *,
        collection: str,
        url: str = "http://localhost:6333",
        api_key: str | None = None,
        embed_fn: Callable[[str], Awaitable[list[float]]] | None = None,
        client: Any | None = None,
        vector_name: str | None = None,
    ) -> None:
        self.collection = collection
        self.url = url
        self.api_key = api_key
        self.embed_fn = embed_fn
        self.vector_name = vector_name
        self._client = client

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from qdrant_client import QdrantClient
        except ImportError as exc:
            raise ImportError("请安装 agent-base[retrieval] 以启用 Qdrant 支持") from exc
        self._client = QdrantClient(url=self.url, api_key=self.api_key)
        return self._client

    async def aretrieve(
        self,
        query: str,
        ctx: RunContext,
        *,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[DocumentHit]:
        if self.embed_fn is None:
            raise RuntimeError("QdrantVectorRetriever 需要 embed_fn 将查询转为向量")
        vector = await self.embed_fn(query)
        client = self._ensure_client()

        query_filter = None
        if filters:
            try:
                from qdrant_client.http import models as qmodels

                must = [
                    qmodels.FieldCondition(key=k, match=qmodels.MatchValue(value=v))
                    for k, v in filters.items()
                ]
                query_filter = qmodels.Filter(must=must)
            except Exception:  # noqa: BLE001
                query_filter = None

        # qdrant-client 同步 search；在线程中跑避免阻塞可由业务优化，此处直接调用
        kwargs: dict[str, Any] = {
            "collection_name": self.collection,
            "query_vector": vector if self.vector_name is None else (self.vector_name, vector),
            "limit": top_k,
            "query_filter": query_filter,
            "with_payload": True,
        }
        # 兼容新旧 API：优先 query_points，回退 search
        if hasattr(client, "search"):
            points = client.search(**kwargs)
        else:
            response = client.query_points(
                collection_name=self.collection,
                query=vector,
                limit=top_k,
                query_filter=query_filter,
                with_payload=True,
            )
            points = response.points

        hits: list[DocumentHit] = []
        for point in points:
            payload = dict(getattr(point, "payload", None) or {})
            content = str(payload.get("content") or payload.get("text") or "")
            hits.append(
                DocumentHit(
                    id=str(getattr(point, "id", "")),
                    content=content,
                    score=float(getattr(point, "score", 0.0) or 0.0),
                    metadata={
                        **payload,
                        "tenant_id": ctx.tenant_id,
                    },
                )
            )
        return hits
