"""检查点存储适配器接口（后续对接 LangGraph checkpointer 后端）。"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class CheckpointStore(Protocol):
    """薄适配层 — 不重新发明 LangGraph 检查点协议。"""

    async def get(self, thread_id: str) -> dict[str, Any] | None:
        ...

    async def put(self, thread_id: str, checkpoint: dict[str, Any]) -> None:
        ...

    async def delete(self, thread_id: str) -> None:
        ...


class InMemoryCheckpointStore:
    """Phase 1 内存存储，用于测试与本地运行。"""

    def __init__(self) -> None:
        self._data: dict[str, dict[str, Any]] = {}

    async def get(self, thread_id: str) -> dict[str, Any] | None:
        return self._data.get(thread_id)

    async def put(self, thread_id: str, checkpoint: dict[str, Any]) -> None:
        self._data[thread_id] = checkpoint

    async def delete(self, thread_id: str) -> None:
        self._data.pop(thread_id, None)
