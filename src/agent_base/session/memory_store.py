"""内存版会话存储。"""

from __future__ import annotations

from copy import deepcopy
from datetime import UTC, datetime

from agent_base.session.models import Session


class InMemorySessionStore:
    """进程内 SessionStore，用于测试与本地开发。"""

    def __init__(self) -> None:
        self._items: dict[str, Session] = {}

    async def create(self, session: Session) -> Session:
        stored = deepcopy(session)
        self._items[stored.id] = stored
        return deepcopy(stored)

    async def get(self, session_id: str) -> Session | None:
        item = self._items.get(session_id)
        return deepcopy(item) if item else None

    async def update(self, session: Session) -> Session:
        if session.id not in self._items:
            raise KeyError(f"会话不存在: {session.id}")
        session.updated_at = datetime.now(UTC)
        self._items[session.id] = deepcopy(session)
        return deepcopy(session)

    async def delete(self, session_id: str) -> None:
        self._items.pop(session_id, None)

    async def list(
        self,
        *,
        tenant_id: str | None = None,
        user_id: str | None = None,
        limit: int = 100,
    ) -> list[Session]:
        result: list[Session] = []
        for item in self._items.values():
            if tenant_id is not None and item.tenant_id != tenant_id:
                continue
            if user_id is not None and item.user_id != user_id:
                continue
            result.append(deepcopy(item))
            if len(result) >= limit:
                break
        return result
