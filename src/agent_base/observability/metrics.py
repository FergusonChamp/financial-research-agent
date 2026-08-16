"""基础指标接口。"""

from __future__ import annotations

from collections import defaultdict
from typing import Protocol, runtime_checkable


@runtime_checkable
class Metrics(Protocol):
    def incr(self, name: str, value: float = 1.0, tags: dict[str, str] | None = None) -> None:
        ...

    def timing(self, name: str, value_ms: float, tags: dict[str, str] | None = None) -> None:
        ...


class InMemoryMetrics:
    def __init__(self) -> None:
        self.counters: dict[str, float] = defaultdict(float)
        self.timings: dict[str, list[float]] = defaultdict(list)

    def incr(self, name: str, value: float = 1.0, tags: dict[str, str] | None = None) -> None:
        key = self._key(name, tags)
        self.counters[key] += value

    def timing(self, name: str, value_ms: float, tags: dict[str, str] | None = None) -> None:
        key = self._key(name, tags)
        self.timings[key].append(value_ms)

    @staticmethod
    def _key(name: str, tags: dict[str, str] | None) -> str:
        if not tags:
            return name
        suffix = ",".join(f"{k}={v}" for k, v in sorted(tags.items()))
        return f"{name}|{suffix}"
