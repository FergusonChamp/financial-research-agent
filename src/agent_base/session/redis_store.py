"""基于 Redis 的会话存储。"""

from __future__ import annotations

from copy import deepcopy
from datetime import UTC, datetime
from typing import Any

from agent_base.session.models import Session
from agent_base.storage.redis import RedisClient

KEY_PREFIX = "agent:session:"


def _session_to_dict(session: Session) -> dict[str, Any]:
    return {
        "id": session.id,
        "tenant_id": session.tenant_id,
        "user_id": session.user_id,
        "metadata": dict(session.metadata),
        "created_at": session.created_at.isoformat(),
        "updated_at": session.updated_at.isoformat(),
    }


def _session_from_dict(data: dict[str, Any]) -> Session:
    return Session(
        id=str(data["id"]),
        tenant_id=str(data.get("tenant_id", "default")),
        user_id=str(data.get("user_id", "anonymous")),
        metadata=dict(data.get("metadata") or {}),
        created_at=datetime.fromisoformat(str(data["created_at"])),
        updated_at=datetime.fromisoformat(str(data["updated_at"])),
    )


class RedisSessionStore:
    """
    Redis 版 SessionStore。

    Key 约定：`agent:session:{id}`；可选 TTL（秒）。
    依赖 `agent-base[storage]`。
    """

    def __init__(self, client: RedisClient, *, ttl_seconds: int | None = None) -> None:
        self.client = client
        self.ttl_seconds = ttl_seconds
        self._index_key = "agent:session:index"

    def _key(self, session_id: str) -> str:
        return f"{KEY_PREFIX}{session_id}"

    async def create(self, session: Session) -> Session:
        stored = deepcopy(session)
        await self.client.set_json(
            self._key(stored.id),
            _session_to_dict(stored),
            ex=self.ttl_seconds,
        )
        # 简易索引：集合成员为 session_id（列表过滤用）
        raw = self.client.raw if self.client._client is not None else None
        if raw is None:
            await self.client.connect()
            raw = self.client.raw
        await raw.sadd(self._index_key, stored.id)
        return deepcopy(stored)

    async def get(self, session_id: str) -> Session | None:
        data = await self.client.get_json(self._key(session_id))
        if data is None:
            return None
        return _session_from_dict(data)

    async def update(self, session: Session) -> Session:
        existing = await self.get(session.id)
        if existing is None:
            raise KeyError(f"会话不存在: {session.id}")
        session.updated_at = datetime.now(UTC)
        await self.client.set_json(
            self._key(session.id),
            _session_to_dict(session),
            ex=self.ttl_seconds,
        )
        return deepcopy(session)

    async def delete(self, session_id: str) -> None:
        await self.client.delete(self._key(session_id))
        if self.client._client is not None:
            await self.client.raw.srem(self._index_key, session_id)

    async def list(
        self,
        *,
        tenant_id: str | None = None,
        user_id: str | None = None,
        limit: int = 100,
    ) -> list[Session]:
        if self.client._client is None:
            await self.client.connect()
        ids = await self.client.raw.smembers(self._index_key)
        result: list[Session] = []
        for sid in ids:
            item = await self.get(str(sid))
            if item is None:
                continue
            if tenant_id is not None and item.tenant_id != tenant_id:
                continue
            if user_id is not None and item.user_id != user_id:
                continue
            result.append(item)
            if len(result) >= limit:
                break
        return result
