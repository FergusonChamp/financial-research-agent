"""接口与 memory 占位实现的杂项单元测试。"""

from __future__ import annotations

import pytest

from agent_base.agent_core.context import RunContext
from agent_base.evaluation.base import EvalCase, EvalRunner
from agent_base.evaluation.scorers import ExactMatchScorer
from agent_base.memory.short_term import InMemoryShortTermMemory
from agent_base.retrieval.base import NoOpRetriever
from agent_base.security.auth import AllowAllAuth
from agent_base.workflow.checkpoint import InMemoryCheckpointStore


@pytest.mark.asyncio
async def test_short_term_memory() -> None:
    mem = InMemoryShortTermMemory()
    await mem.put("s1", "k", "v")
    assert await mem.get("s1", "k") == "v"
    await mem.clear("s1")
    assert await mem.get("s1", "k") is None


@pytest.mark.asyncio
async def test_noop_retriever() -> None:
    hits = await NoOpRetriever().aretrieve("q", RunContext())
    assert hits == []


@pytest.mark.asyncio
async def test_eval_exact_match() -> None:
    runner = EvalRunner(ExactMatchScorer())

    async def producer(case: EvalCase):
        return case.expected

    results = await runner.run(
        [EvalCase(id="1", input={}, expected="yes")],
        producer,
    )
    assert results[0].passed is True


@pytest.mark.asyncio
async def test_auth_allow_all() -> None:
    principal = await AllowAllAuth().authenticate({"api_key": "k", "tenant_id": "t"})
    assert principal.tenant_id == "t"


@pytest.mark.asyncio
async def test_checkpoint_store() -> None:
    store = InMemoryCheckpointStore()
    await store.put("t1", {"state": {"a": 1}})
    assert (await store.get("t1"))["state"]["a"] == 1
    await store.delete("t1")
    assert await store.get("t1") is None
