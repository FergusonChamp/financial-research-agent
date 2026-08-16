"""结构化 Planner。"""

from __future__ import annotations

from typing import Any

__all__ = ["PlanValidationError", "StructuredPlanner", "validate_plan"]


def __getattr__(name: str) -> Any:
    if name == "StructuredPlanner":
        from financial_agent.planner.planner import StructuredPlanner

        return StructuredPlanner
    if name in {"PlanValidationError", "validate_plan"}:
        from financial_agent.planner.validator import PlanValidationError, validate_plan

        return {"PlanValidationError": PlanValidationError, "validate_plan": validate_plan}[
            name
        ]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
