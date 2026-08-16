"""研究能力（Research Capability）模型。"""

from __future__ import annotations

from pydantic import BaseModel, Field


class ResearchCapability(BaseModel):
    """可注册的研究能力：Requirement → Executor 的契约。"""

    id: str
    name: str
    description: str = ""
    requirement_types: list[str] = Field(default_factory=list)
    supported_metrics: list[str] = Field(default_factory=list)
    supported_topics: list[str] = Field(default_factory=list)
    executor: str  # research | financial | valuation | analysis
    task_type: str  # retrieval | calculation | valuation | analysis | research
    data_sources: list[str] = Field(default_factory=list)
    output_types: list[str] = Field(default_factory=list)
    confidence: float = 1.0


class CapabilityAssignment(BaseModel):
    """单个 Requirement 的能力指派结果。"""

    requirement_id: str
    capability_id: str | None = None
    executor: str | None = None
    task_type: str | None = None
    matched: bool = False
    reason: str = ""
    status: str = "unsupported"  # assigned | unsupported
    entity: str | None = None
    metric: str | None = None
    topic: str | None = None
    required: bool = True


class CapabilityPlan(BaseModel):
    """RequirementSchema 经 Resolver 后的能力执行计划。"""

    question_type: str = ""
    research_question: str = ""
    assignments: list[CapabilityAssignment] = Field(default_factory=list)
    blocked_requirements: list[str] = Field(default_factory=list)
    coverage_score: float = 0.0


__all__ = [
    "CapabilityAssignment",
    "CapabilityPlan",
    "ResearchCapability",
]
