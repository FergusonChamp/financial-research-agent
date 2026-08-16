"""基于 Redis 的检查点存储（workflow 内薄 KV 适配，非 LangGraph 官方 checkpointer）。"""

from __future__ import annotations

from typing import Any

from agent_base.storage.redis import RedisClient

KEY_PREFIX = "agent:checkpoint:"


class RedisCheckpointStore:
    """
    Redis 版 CheckpointStore。

    Key：`agent:checkpoint:{thread_id}`；值为 JSON：`{"state": {...}, ...}`。
    """

    def __init__(self, client: RedisClient, *, ttl_seconds: int | None = None) -> None:
        self.client = client
        self.ttl_seconds = ttl_seconds

    def _key(self, thread_id: str) -> str:
        return f"{KEY_PREFIX}{thread_id}"

    async def get(self, thread_id: str) -> dict[str, Any] | None:
        data = await self.client.get_json(self._key(thread_id))
        if data is None:
            return None
        return dict(data)

    async def put(self, thread_id: str, checkpoint: dict[str, Any]) -> None:
        await self.client.set_json(self._key(thread_id), checkpoint, ex=self.ttl_seconds)

    async def delete(self, thread_id: str) -> None:
        await self.client.delete(self._key(thread_id))
