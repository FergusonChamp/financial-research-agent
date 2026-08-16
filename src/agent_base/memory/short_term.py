"""短期（会话）记忆接口。"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from agent_base.memory.base import MemoryItem


@runtime_checkable
class ShortTermMemory(Protocol):
    async def get(self, session_id: str, key: str) -> Any | None:
        ...

    async def put(
        self,
        session_id: str,
        key: str,
        value: Any,
        *,
        ttl_seconds: int | None = None,
    ) -> None:
        ...

    async def clear(self, session_id: str) -> None:
        ...


class InMemoryShortTermMemory:
    """
    进程内短期记忆。

    同时实现旧 API（get/put/clear）与统一 Memory（save/search/delete）。
    namespace 近似对应 session_id。
    """

    def __init__(self) -> None:
        self._store: dict[str, dict[str, Any]] = {}
        self._meta: dict[str, dict[str, dict[str, Any]]] = {}

    async def get(self, session_id: str, key: str) -> Any | None:
        return self._store.get(session_id, {}).get(key)

    async def put(
        self,
        session_id: str,
        key: str,
        value: Any,
        *,
        ttl_seconds: int | None = None,
    ) -> None:
        self._store.setdefault(session_id, {})[key] = value

    async def clear(self, session_id: str) -> None:
        self._store.pop(session_id, None)
        self._meta.pop(session_id, None)

    async def save(
        self,
        key: str,
        value: Any,
        *,
        namespace: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        ns = namespace or "default"
        self._store.setdefault(ns, {})[key] = value
        self._meta.setdefault(ns, {})[key] = dict(metadata or {})

    async def search(
        self,
        query: str,
        *,
        namespace: str | None = None,
        top_k: int = 5,
    ) -> list[MemoryItem]:
        ns = namespace or "default"
        bucket = self._store.get(ns, {})
        meta_bucket = self._meta.get(ns, {})
        hits: list[MemoryItem] = []
        q = query.lower()
        for key, value in bucket.items():
            text = f"{key} {value}".lower()
            if q in text or not q:
                hits.append(
                    MemoryItem(
                        key=key,
                        value=value,
                        namespace=ns,
                        metadata=dict(meta_bucket.get(key, {})),
                        score=1.0 if q and q in text else 0.5,
                    )
                )
        hits.sort(key=lambda item: item.score, reverse=True)
        return hits[:top_k]

    async def delete(self, key: str, *, namespace: str | None = None) -> None:
        ns = namespace or "default"
        if ns in self._store:
            self._store[ns].pop(key, None)
        if ns in self._meta:
            self._meta[ns].pop(key, None)
