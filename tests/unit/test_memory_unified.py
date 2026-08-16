"""统一 Memory 接口测试。"""

from __future__ import annotations

import pytest

from agent_base.memory import InMemoryLongTermMemory, InMemoryShortTermMemory, MemoryRecord


@pytest.mark.asyncio
async def test_short_term_unified_memory() -> None:
    mem = InMemoryShortTermMemory()
    await mem.save("k1", "hello world", namespace="s1", metadata={"t": 1})
    hits = await mem.search("hello", namespace="s1")
    assert len(hits) == 1
    assert hits[0].key == "k1"
    await mem.delete("k1", namespace="s1")
    assert await mem.search("hello", namespace="s1") == []


@pytest.mark.asyncio
async def test_long_term_old_and_unified() -> None:
    mem = InMemoryLongTermMemory()
    await mem.write(MemoryRecord(id="r1", content="sample knowledge base"), tenant_id="t1")
    records = await mem.search("knowledge", tenant_id="t1")
    assert len(records) == 1
    assert records[0].id == "r1"

    await mem.save("r2", "Shared Kernel", namespace="t1")
    items = await mem.search("Kernel", namespace="t1")
    assert any(i.key == "r2" for i in items)
    await mem.delete("r2", namespace="t1")
    items2 = await mem.search("Kernel", namespace="t1")
    assert items2 == []
