"""长期记忆接口（跨会话事实 / 摘要）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable
from uuid import uuid4

from agent_base.memory.base import MemoryItem


@dataclass
class MemoryRecord:
    id: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    score: float = 0.0


@runtime_checkable
class LongTermMemory(Protocol):
    async def search(self, query: str, *, tenant_id: str, top_k: int = 5) -> list[MemoryRecord]:
        ...

    async def write(self, record: MemoryRecord, *, tenant_id: str) -> None:
        ...


class NoOpLongTermMemory:
    async def search(self, query: str, *, tenant_id: str, top_k: int = 5) -> list[MemoryRecord]:
        return []

    async def write(self, record: MemoryRecord, *, tenant_id: str) -> None:
        return None


class InMemoryLongTermMemory:
    """
    可测的内存长期记忆。

    - 旧 API：write / search(tenant_id=...) -> MemoryRecord
    - 统一 Memory：save / search(namespace=...) / delete -> MemoryItem
    """

    def __init__(self) -> None:
        self._records: dict[str, list[MemoryRecord]] = {}

    async def write(self, record: MemoryRecord, *, tenant_id: str) -> None:
        self._records.setdefault(tenant_id, []).append(record)

    async def search(  # noqa: PLR0911
        self,
        query: str,
        *,
        tenant_id: str | None = None,
        namespace: str | None = None,
        top_k: int = 5,
        as_items: bool = False,
    ) -> list[MemoryRecord] | list[MemoryItem]:
        """
        兼容旧租户检索与统一 Memory 检索。

        - 传入 tenant_id 且未要求 as_items：返回 MemoryRecord
        - 传入 namespace 或 as_items=True：返回 MemoryItem
        """
        ns = namespace if namespace is not None else (tenant_id or "default")
        want_items = as_items or (namespace is not None and tenant_id is None)
        records = self._match(query, ns, top_k)
        if want_items:
            return [
                MemoryItem(
                    key=r.id,
                    value=r.content,
                    namespace=ns,
                    metadata=dict(r.metadata),
                    score=r.score,
                )
                for r in records
            ]
        return records

    def _match(self, query: str, ns: str, top_k: int) -> list[MemoryRecord]:
        items = self._records.get(ns, [])
        q = query.lower()
        scored: list[MemoryRecord] = []
        for item in items:
            if not q:
                score = 0.5
            elif q in item.content.lower() or q in item.id.lower():
                score = 1.0
            else:
                continue
            scored.append(
                MemoryRecord(
                    id=item.id,
                    content=item.content,
                    metadata=dict(item.metadata),
                    score=score,
                )
            )
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_k]

    async def save(
        self,
        key: str,
        value: Any,
        *,
        namespace: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        tenant = namespace or "default"
        await self.write(
            MemoryRecord(
                id=key or str(uuid4()),
                content=str(value),
                metadata=dict(metadata or {}),
            ),
            tenant_id=tenant,
        )

    async def delete(self, key: str, *, namespace: str | None = None) -> None:
        ns = namespace or "default"
        records = self._records.get(ns, [])
        self._records[ns] = [r for r in records if r.id != key]
