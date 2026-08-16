"""RedisShortTermMemory 契约测试（mock）。"""

from __future__ import annotations

from typing import Any

import pytest

from agent_base.memory import RedisShortTermMemory
from agent_base.storage.redis import RedisClient


class FakeRedisClient(RedisClient):
    def __init__(self) -> None:
        super().__init__()
        self._data: dict[str, str] = {}
        self._sets: dict[str, set[str]] = {}
        self._client = object()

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
async def test_redis_short_term_memory() -> None:
    mem = RedisShortTermMemory(FakeRedisClient(), ttl_seconds=120)
    await mem.save("k1", "hello redis", namespace="s1", metadata={"t": 1})
    hits = await mem.search("hello", namespace="s1")
    assert len(hits) == 1
    assert hits[0].key == "k1"
    assert await mem.get("s1", "k1") == "hello redis"
    await mem.delete("k1", namespace="s1")
    assert await mem.search("hello", namespace="s1") == []
