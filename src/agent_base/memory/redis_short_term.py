"""基于 Redis 的短期记忆（统一 Memory + ShortTermMemory）。"""

from __future__ import annotations

from typing import Any

from agent_base.memory.base import MemoryItem
from agent_base.storage.redis import RedisClient

KEY_PREFIX = "agent:memory:"


class RedisShortTermMemory:
    """
    Redis 短期记忆。

    - 旧 API：get/put/clear（session_id）
    - 统一 Memory：save/search/delete（namespace≈session_id）
    - Key：`agent:memory:{namespace}:{key}`
    - **不**做自动摘要 / 智能遗忘
    """

    def __init__(self, client: RedisClient, *, ttl_seconds: int | None = 86400) -> None:
        self.client = client
        self.ttl_seconds = ttl_seconds

    def _key(self, namespace: str, key: str) -> str:
        return f"{KEY_PREFIX}{namespace}:{key}"

    def _index(self, namespace: str) -> str:
        return f"{KEY_PREFIX}{namespace}:__keys__"

    async def get(self, session_id: str, key: str) -> Any | None:
        data = await self.client.get_json(self._key(session_id, key))
        if data is None:
            return None
        return data.get("value")

    async def put(
        self,
        session_id: str,
        key: str,
        value: Any,
        *,
        ttl_seconds: int | None = None,
    ) -> None:
        await self.save(key, value, namespace=session_id, metadata=None)
        # save 已写；若调用方指定 ttl，再覆盖
        if ttl_seconds is not None:
            await self.client.set_json(
                self._key(session_id, key),
                {"value": value, "metadata": {}},
                ex=ttl_seconds,
            )

    async def clear(self, session_id: str) -> None:
        if self.client._client is None:
            await self.client.connect()
        members = await self.client.raw.smembers(self._index(session_id))
        for key in members:
            await self.client.delete(self._key(session_id, str(key)))
        await self.client.delete(self._index(session_id))

    async def save(
        self,
        key: str,
        value: Any,
        *,
        namespace: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        ns = namespace or "default"
        await self.client.set_json(
            self._key(ns, key),
            {"value": value, "metadata": dict(metadata or {})},
            ex=self.ttl_seconds,
        )
        if self.client._client is None:
            await self.client.connect()
        await self.client.raw.sadd(self._index(ns), key)

    async def search(
        self,
        query: str,
        *,
        namespace: str | None = None,
        top_k: int = 5,
    ) -> list[MemoryItem]:
        ns = namespace or "default"
        if self.client._client is None:
            await self.client.connect()
        members = await self.client.raw.smembers(self._index(ns))
        q = query.lower()
        hits: list[MemoryItem] = []
        for key in members:
            data = await self.client.get_json(self._key(ns, str(key)))
            if data is None:
                continue
            value = data.get("value")
            text = f"{key} {value}".lower()
            if q and q not in text:
                continue
            hits.append(
                MemoryItem(
                    key=str(key),
                    value=value,
                    namespace=ns,
                    metadata=dict(data.get("metadata") or {}),
                    score=1.0 if q else 0.5,
                )
            )
        hits.sort(key=lambda item: item.score, reverse=True)
        return hits[:top_k]

    async def delete(self, key: str, *, namespace: str | None = None) -> None:
        ns = namespace or "default"
        await self.client.delete(self._key(ns, key))
        if self.client._client is None:
            await self.client.connect()
        await self.client.raw.srem(self._index(ns), key)
