"""Planner / Validator 单元测试。"""

from __future__ import annotations

import pytest

from financial_agent.planner.planner import StructuredPlanner
from financial_agent.planner.validator import PlanValidationError, validate_plan
from financial_agent.evidence.schemas import ResearchPlan, ResearchTask, TaskType


def test_resolve_moutai_entity():
    planner = StructuredPlanner()
    entity = planner.resolve_entity("分析贵州茅台未来投资价值")
    assert entity.name == "贵州茅台"
    # 生产 ticker 由 AshareEntityProvider 解析；模板路径仅提取名称
    assert entity.ticker is None


def test_resolve_entity_with_code():
    planner = StructuredPlanner()
    entity = planner.resolve_entity("分析 600519 投资价值")
    assert entity.ticker == "600519"


def test_default_plan_is_structured_and_valid():
    planner = StructuredPlanner(
        tool_whitelist={
            "financial_retrieval",
            "financial_calculator",
            "company_resolver",
            "financial_data",
        }
    )
    entity = planner.resolve_entity("分析贵州茅台未来投资价值")
    period = planner.resolve_period("分析贵州茅台未来投资价值")
    plan = planner.build_default_plan(
        query="分析贵州茅台未来投资价值",
        entity=entity,
        period=period,
    )
    assert plan.entity == "贵州茅台"
    assert len(plan.tasks) == 3
    assert plan.execution_order == [
        "financial_report",
        "financial_metrics",
        "valuation",
    ]
    assert all(isinstance(t.type, TaskType) for t in plan.tasks)


def test_plan_rejects_unknown_tool():
    plan = ResearchPlan(
        entity="贵州茅台",
        tasks=[
            ResearchTask(
                id="t1",
                type=TaskType.RETRIEVAL,
                goal="x",
                required_tools=["not_a_tool"],
            )
        ],
    )
    with pytest.raises(PlanValidationError):
        validate_plan(plan)
