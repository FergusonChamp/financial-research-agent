"""统一记忆协议。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass
class MemoryItem:
    """统一记忆条目。"""

    key: str
    value: Any
    namespace: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    score: float = 0.0


@runtime_checkable
class Memory(Protocol):
    """统一记忆接口：save / search / delete。"""

    async def save(
        self,
        key: str,
        value: Any,
        *,
        namespace: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        ...

    async def search(
        self,
        query: str,
        *,
        namespace: str | None = None,
        top_k: int = 5,
    ) -> list[MemoryItem]:
        ...

    async def delete(self, key: str, *, namespace: str | None = None) -> None:
        ...
