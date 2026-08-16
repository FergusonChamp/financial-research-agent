"""RedisSessionStore 契约测试（mock RedisClient）。"""

from __future__ import annotations

from typing import Any

import pytest

from agent_base.session import RedisSessionStore, Session
from agent_base.storage.redis import RedisClient


class FakeRedisClient(RedisClient):
    def __init__(self) -> None:
        super().__init__()
        self._data: dict[str, str] = {}
        self._sets: dict[str, set[str]] = {}
        self._client = object()  # mark connected

        class _Raw:
            def __init__(self, outer: FakeRedisClient) -> None:
                self.outer = outer

            async def sadd(self, key: str, member: str) -> None:
                self.outer._sets.setdefault(key, set()).add(member)

            async def srem(self, key: str, member: str) -> None:
                self.outer._sets.get(key, set()).discard(member)

            async def smembers(self, key: str) -> set[str]:
                return set(self.outer._sets.get(key, set()))

        self._raw = _Raw(self)

    @property
    def raw(self) -> Any:
        return self._raw

    async def connect(self) -> None:
        return None

    async def get(self, key: str) -> str | None:
        return self._data.get(key)

    async def set(self, key: str, value: str, *, ex: int | None = None) -> None:
        self._data[key] = value
        self.last_ex = ex

    async def delete(self, key: str) -> None:
        self._data.pop(key, None)


@pytest.mark.asyncio
async def test_redis_session_crud() -> None:
    client = FakeRedisClient()
    store = RedisSessionStore(client, ttl_seconds=60)
    created = await store.create(Session(tenant_id="t1", user_id="u1"))
    assert client.last_ex == 60
    got = await store.get(created.id)
    assert got is not None and got.user_id == "u1"
    got.metadata["x"] = 1
    updated = await store.update(got)
    assert updated.metadata["x"] == 1
    listed = await store.list(tenant_id="t1")
    assert len(listed) == 1
    await store.delete(created.id)
    assert await store.get(created.id) is None
