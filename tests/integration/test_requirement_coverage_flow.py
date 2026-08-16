"""Requirement 从规划传播到检索 coverage 的集成测试。"""

from __future__ import annotations

import pytest
from agent_base.agent_core.context import RunContext

from financial_agent.agent.nodes import FinancialNodeFactory
from financial_agent.context.context_builder import build_intent_context
from financial_agent.evidence.schemas import (
    DateRange,
    EntityRef,
    Evidence,
    TaskResult,
)
from financial_agent.memory.research_memory import ResearchMemoryStore
from financial_agent.planner.planner import StructuredPlanner


class _RetrievalEngine:
    async def execute_task(self, task, **_kwargs):
        return TaskResult(
            task_id=task.id,
            success=True,
            evidence=[
                Evidence(
                    id="e1",
                    source="annual_report",
                    document="甲公司2024年报",
                    period="2024",
                    content="2024 年财务摘要",
                    metadata={
                        "company": "甲公司",
                        "ticker": "000001",
                        "revenue": 12,
                        "net_profit": 2,
                    },
                )
            ],
        )


@pytest.mark.asyncio
async def test_plan_requirement_propagates_and_retrieval_marks_partial():
    query = "分析甲公司2023至2024年的净利率"
    period = DateRange(start="2023", end="2024", label="2023-2024")
    entity = EntityRef(name="甲公司", ticker="000001")
    intent_context = build_intent_context(
        query=query,
        entities=[entity],
        analysis_period=period,
    )
    planner = StructuredPlanner()
    plan = await planner.create_plan(
        query=query,
        entity=entity,
        period=period,
        state={
            "context": {"intent_context": intent_context.model_dump()},
            "requirement": intent_context.requirement.model_dump(),
        },
    )
    assert plan.requirement is not None
    assert "net_margin" in plan.requirement.required_metrics

    retrieval_task = next(
        task for task in plan.tasks if task.type.value in {"retrieval", "research"}
    )
    factory = FinancialNodeFactory(
        planner=planner,
        engine=_RetrievalEngine(),  # type: ignore[arg-type]
        memory=ResearchMemoryStore(),
        run_context=RunContext(tenant_id="t", user_id="u", permissions=["*"]),
        tool_executor=None,  # type: ignore[arg-type]
    )
    out = await factory.execute_task(
        {
            "query": query,
            "entity": entity.model_dump(),
            "analysis_period": period.model_dump(),
            "intent": {
                "focus_areas": ["profitability"],
                "requirement": plan.requirement.model_dump(),
            },
            "requirement": plan.requirement.model_dump(),
            "plan": plan.model_dump(),
            "task_status": {retrieval_task.id: "ready"},
            "current_task_id": retrieval_task.id,
            "evidence_ledger": [],
            "calculations": [],
            "claims": [],
            "metadata": {},
            "context": {},
        }
    )
    result = out["metadata"]["last_task_result"]
    assert result["success"] is True
    assert result["metadata"]["completion"] == "partial"
    assert result["metadata"]["coverage"]["complete"] is False
    assert any(
        item["code"] == "missing_period"
        for item in result["metadata"]["missing_fields"]
    )
