"""Checkpoint 自动 put + resume 测试。"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import pytest

from agent_base.agent_core.context import RunContext
from agent_base.workflow import InMemoryCheckpointStore, WorkflowRunner
from agent_base.workflow.redis_checkpoint import RedisCheckpointStore


class _Graph:
    async def ainvoke(
        self,
        state: dict[str, Any],
        config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {**state, "ok": True}


@pytest.mark.asyncio
async def test_invoke_auto_put_and_resume() -> None:
    store = InMemoryCheckpointStore()
    runner = WorkflowRunner(checkpoint_store=store)
    ctx = RunContext(session_id="thread-1")
    final = await runner.invoke(_Graph(), {"messages": []}, ctx=ctx)
    assert final["ok"] is True
    saved = await store.get("thread-1")
    assert saved is not None and saved["state"]["ok"] is True

    resumed = await runner.resume(_Graph(), "thread-1", ctx=ctx)
    assert resumed["ok"] is True


@pytest.mark.asyncio
async def test_redis_checkpoint_store_mock() -> None:
    client = AsyncMock()
    client.get_json = AsyncMock(return_value=None)
    client.set_json = AsyncMock()
    client.delete = AsyncMock()
    store = RedisCheckpointStore(client, ttl_seconds=10)
    await store.put("t1", {"state": {"a": 1}})
    client.set_json.assert_awaited()
    client.get_json.return_value = {"state": {"a": 1}}
    assert (await store.get("t1"))["state"]["a"] == 1
    await store.delete("t1")
    client.delete.assert_awaited_with("agent:checkpoint:t1")
