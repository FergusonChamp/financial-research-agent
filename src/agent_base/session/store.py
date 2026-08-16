"""会话持久化抽象。"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from agent_base.session.models import Session


@runtime_checkable
class SessionStore(Protocol):
    """会话存储协议；具体后端（PG 等）由业务侧实现。"""

    async def create(self, session: Session) -> Session:
        ...

    async def get(self, session_id: str) -> Session | None:
        ...

    async def update(self, session: Session) -> Session:
        ...

    async def delete(self, session_id: str) -> None:
        ...

    async def list(
        self,
        *,
        tenant_id: str | None = None,
        user_id: str | None = None,
        limit: int = 100,
    ) -> list[Session]:
        ...
