"""执行引擎。"""

from __future__ import annotations

from typing import Any

__all__ = ["BoundedExecutionEngine", "route_task_type"]


def __getattr__(name: str) -> Any:
    if name == "BoundedExecutionEngine":
        from financial_agent.executor.engine import BoundedExecutionEngine

        return BoundedExecutionEngine
    if name == "route_task_type":
        from financial_agent.executor.router import route_task_type

        return route_task_type
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
