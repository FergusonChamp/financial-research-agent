"""PostgreSQL 异步客户端封装（asyncpg 可选）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class PostgresSettings:
    host: str = "localhost"
    port: int = 5432
    user: str = "agent"
    password: str = "agent"
    database: str = "agent_base"

    @property
    def dsn(self) -> str:
        return (
            f"postgresql://{self.user}:{self.password}"
            f"@{self.host}:{self.port}/{self.database}"
        )


class PostgresClient:
    """最小连接管理与健康检查。不含领域 SQL。"""

    def __init__(self, settings: PostgresSettings | None = None) -> None:
        self.settings = settings or PostgresSettings()
        self._pool: Any = None

    async def connect(self) -> None:
        try:
            import asyncpg
        except ImportError as exc:
            raise ImportError("请安装 agent-base[storage] 以启用 PostgreSQL 支持") from exc
        self._pool = await asyncpg.create_pool(dsn=self.settings.dsn, min_size=1, max_size=5)

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    async def healthcheck(self) -> bool:
        if self._pool is None:
            await self.connect()
        assert self._pool is not None
        async with self._pool.acquire() as conn:
            value = await conn.fetchval("SELECT 1")
            return value == 1

    async def fetch(self, query: str, *args: Any) -> list[Any]:
        if self._pool is None:
            await self.connect()
        assert self._pool is not None
        async with self._pool.acquire() as conn:
            return await conn.fetch(query, *args)
