"""会话存储测试。"""

from __future__ import annotations

import pytest

from agent_base.session import InMemorySessionStore, Session


@pytest.mark.asyncio
async def test_session_crud() -> None:
    store = InMemorySessionStore()
    session = Session(tenant_id="t1", user_id="u1", metadata={"ch": 1})
    created = await store.create(session)
    got = await store.get(created.id)
    assert got is not None
    assert got.user_id == "u1"

    got.metadata["ch"] = 2
    updated = await store.update(got)
    assert updated.metadata["ch"] == 2

    listed = await store.list(tenant_id="t1", user_id="u1")
    assert len(listed) == 1

    await store.delete(created.id)
    assert await store.get(created.id) is None
