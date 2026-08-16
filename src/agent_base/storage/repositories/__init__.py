"""运行 / 会话持久化的可选仓库接口（Phase 2）。"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class RunRepository(Protocol):
    async def save_run(self, run_id: str, payload: dict[str, Any]) -> None:
        ...

    async def get_run(self, run_id: str) -> dict[str, Any] | None:
        ...
