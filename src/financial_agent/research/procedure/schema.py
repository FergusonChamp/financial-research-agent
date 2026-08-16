"""Research Procedure：研究应如何展开（非 Executor）。"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class ResearchStep(BaseModel):
    id: str
    name: str
    objective: str
    capability_id: str | None = None
    # 声明式研究方法语义（非 Registry）；与 required_capabilities 按下标 zip
    research_methods: list[str] = Field(default_factory=list)
    required_capabilities: list[str] = Field(default_factory=list)
    requirement_ids: list[str] = Field(default_factory=list)
    input_requirements: list[str] = Field(default_factory=list)
    output_types: list[str] = Field(default_factory=list)
    depends_on: list[str] = Field(default_factory=list)
    # 声明式完成判据（非规则引擎）
    completion_criteria: list[str] = Field(default_factory=list)
    task_type: str = "retrieval"
    # must：影响 critical_incomplete；should：仅 soft_incomplete
    priority: Literal["must", "should"] = "must"
    # 兼容旧字段：required=False 视为 should
    required: bool = True
    status: str = "pending"  # pending|ready|running|completed|partial|blocked|unsupported

    @model_validator(mode="after")
    def _sync_priority_required(self) -> ResearchStep:
        # 显式 required=False 时降为 should（除非已设 should）
        if self.required is False and self.priority == "must":
            self.priority = "should"
        # should 步骤与 required=False 对齐，便于旧逻辑读取
        if self.priority == "should":
            self.required = False
        return self

    def is_must(self) -> bool:
        return self.priority == "must" and self.required is not False


class ResearchProcedure(BaseModel):
    question_type: str
    research_question: str = ""
    steps: list[ResearchStep] = Field(default_factory=list)
    execution_order: list[str] = Field(default_factory=list)
    coverage_requirements: list[str] = Field(default_factory=list)


__all__ = ["ResearchProcedure", "ResearchStep"]
