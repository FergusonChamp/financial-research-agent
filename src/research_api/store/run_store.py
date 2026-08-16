"""进程内 research 运行存储与事件广播（线程安全）。"""

from __future__ import annotations

import asyncio
import threading
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4


@dataclass
class RunRecord:
    research_id: str
    query: str
    status: str = "queued"
    status_message: str = "Queued..."
    trace_id: str | None = None
    state: dict[str, Any] = field(default_factory=dict)
    snapshot: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    _subscribers: list[tuple[asyncio.Queue, asyncio.AbstractEventLoop]] = field(
        default_factory=list, repr=False
    )


class RunStore:
    """内存 RunStore：research_id 映射 RunRecord（可跨线程更新）。"""

    def __init__(self) -> None:
        self._runs: dict[str, RunRecord] = {}
        self._lock = threading.RLock()

    def create(self, query: str) -> RunRecord:
        rid = str(uuid4())
        record = RunRecord(research_id=rid, query=query)
        with self._lock:
            self._runs[rid] = record
        return record

    def get(self, research_id: str) -> RunRecord | None:
        with self._lock:
            return self._runs.get(research_id)

    async def update(self, research_id: str, **fields: Any) -> RunRecord | None:
        return self.update_sync(research_id, **fields)

    def update_sync(self, research_id: str, **fields: Any) -> RunRecord | None:
        with self._lock:
            record = self._runs.get(research_id)
            if record is None:
                return None
            for key, value in fields.items():
                if key == "state" and isinstance(value, dict):
                    record.state = deepcopy(value)
                elif key == "snapshot" and isinstance(value, dict):
                    record.snapshot = deepcopy(value)
                elif key == "metrics" and isinstance(value, dict):
                    record.metrics = dict(value)
                elif hasattr(record, key) and not key.startswith("_"):
                    setattr(record, key, value)
            return record

    async def emit(self, research_id: str, event: dict[str, Any]) -> None:
        self.emit_sync(research_id, event)

    def emit_sync(self, research_id: str, event: dict[str, Any]) -> None:
        with self._lock:
            record = self._runs.get(research_id)
            if record is None:
                return
            payload = {"research_id": research_id, **event}
            record.events.append(payload)
            subscribers = list(record._subscribers)
        for q, loop in subscribers:
            try:
                loop.call_soon_threadsafe(q.put_nowait, payload)
            except Exception:  # noqa: BLE001
                with self._lock:
                    rec = self._runs.get(research_id)
                    if rec and (q, loop) in rec._subscribers:
                        rec._subscribers.remove((q, loop))

    def subscribe(self, research_id: str) -> asyncio.Queue | None:
        record = self.get(research_id)
        if record is None:
            return None
        q: asyncio.Queue = asyncio.Queue(maxsize=256)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return None
        with self._lock:
            record._subscribers.append((q, loop))
        return q

    def unsubscribe(self, research_id: str, q: asyncio.Queue) -> None:
        with self._lock:
            record = self._runs.get(research_id)
            if record is None:
                return
            record._subscribers = [
                pair for pair in record._subscribers if pair[0] is not q
            ]


_STORE: RunStore | None = None
_STORE_LOCK = threading.Lock()


def get_run_store() -> RunStore:
    global _STORE
    with _STORE_LOCK:
        if _STORE is None:
            _STORE = RunStore()
        return _STORE
