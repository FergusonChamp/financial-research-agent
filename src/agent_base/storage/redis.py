"""Redis 客户端封装。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


@dataclass
class RedisSettings:
    url: str = "redis://localhost:6379/0"


class RedisClient:
    def __init__(self, settings: RedisSettings | None = None) -> None:
        self.settings = settings or RedisSettings()
        self._client: Any = None

    async def connect(self) -> None:
        try:
            from redis.asyncio import Redis
        except ImportError as exc:
            raise ImportError("请安装 agent-base[storage] 以启用 Redis 支持") from exc
        self._client = Redis.from_url(self.settings.url, decode_responses=True)

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def healthcheck(self) -> bool:
        if self._client is None:
            await self.connect()
        assert self._client is not None
        return (await self._client.ping()) is True

    @property
    def raw(self) -> Any:
        if self._client is None:
            raise RuntimeError("RedisClient 尚未连接")
        return self._client

    async def _ensure(self) -> Any:
        if self._client is None:
            await self.connect()
        assert self._client is not None
        return self._client

    async def get(self, key: str) -> str | None:
        client = await self._ensure()
        return await client.get(key)

    async def set(self, key: str, value: str, *, ex: int | None = None) -> None:
        client = await self._ensure()
        await client.set(key, value, ex=ex)

    async def delete(self, key: str) -> None:
        client = await self._ensure()
        await client.delete(key)

    async def get_json(self, key: str) -> Any | None:
        raw = await self.get(key)
        if raw is None:
            return None
        return json.loads(raw)

    async def set_json(self, key: str, value: Any, *, ex: int | None = None) -> None:
        await self.set(key, json.dumps(value, ensure_ascii=False, default=str), ex=ex)
