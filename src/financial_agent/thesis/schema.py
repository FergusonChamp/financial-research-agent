"""Research Thesis 模式：研究观点（非买卖建议）。"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ResearchThesis(BaseModel):
    id: str
    statement: str
    supporting_signal_ids: list[str] = Field(default_factory=list)
    supporting_evidence_ids: list[str] = Field(default_factory=list)
    supporting_fact_ids: list[str] = Field(default_factory=list)
    supporting_points: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    confidence: float = 0.5
    counter_arguments: list[str] = Field(default_factory=list)
    key_unknowns: list[str] = Field(default_factory=list)
    validation_questions: list[str] = Field(default_factory=list)
    method: str = "rule_v1"
    metadata: dict[str, Any] = Field(default_factory=dict)


class CounterCheck(BaseModel):
    challenges: list[str] = Field(default_factory=list)
    falsifiers: list[str] = Field(default_factory=list)
    unresolved: list[str] = Field(default_factory=list)
    suggested_retrieval_goals: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


__all__ = ["CounterCheck", "ResearchThesis"]
