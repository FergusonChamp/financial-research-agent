"""任务预算：超限裁剪，禁止因上限导致研究失败。"""

from __future__ import annotations

import asyncio
import json

import pytest

from financial_agent.evidence.schemas import (
    DateRange,
    EntityRef,
    ResearchPlan,
    ResearchTask,
    TaskType,
)
from financial_agent.executor.policy import DEFAULT_TOOL_WHITELIST
from financial_agent.llm.fake_router import FakeModelRouter
from financial_agent.planner.planner import StructuredPlanner
from financial_agent.planner.validator import PlanValidationError, validate_plan

_TOOLS = set(DEFAULT_TOOL_WHITELIST)


def _retrieval(tid: str) -> ResearchTask:
    return ResearchTask(
        id=tid,
        type=TaskType.RETRIEVAL,
        goal=f"goal-{tid}",
        required_tools=["financial_retrieval"],
        completion_criteria=["evidence"],
    )


def test_validate_plan_raise_on_overflow():
    tasks = [_retrieval(f"t{i}") for i in range(5)]
    plan = ResearchPlan(entity="贵州茅台", ticker="600519", period="2022-2024", tasks=tasks)
    with pytest.raises(PlanValidationError, match="任务数超过上限"):
        validate_plan(plan, max_tasks=3, tool_whitelist=_TOOLS, on_overflow="raise")


def test_validate_plan_truncates_by_priority():
    tasks = [
        _retrieval("gap_noise"),
        _retrieval("competition_research"),
        ResearchTask(
            id="financial_metrics",
            type=TaskType.CALCULATION,
            goal="calc",
            depends=["financial_report"],
            required_tools=["financial_calculator"],
            metrics=["cagr"],
        ),
        _retrieval("financial_report"),
        _retrieval("topic_x"),
        ResearchTask(
            id="valuation",
            type=TaskType.VALUATION,
            goal="val",
            depends=["financial_metrics"],
            required_tools=["financial_calculator"],
            metrics=["pe"],
        ),
    ]
    plan = ResearchPlan(entity="贵州茅台", ticker="600519", period="2022-2024", tasks=tasks)
    out = validate_plan(plan, max_tasks=3, tool_whitelist=_TOOLS, on_overflow="truncate")
    ids = {t.id for t in out.tasks}
    assert len(out.tasks) == 3
    assert "financial_report" in ids
    assert "financial_metrics" in ids
    assert "valuation" in ids
    assert any(str(x).startswith("task_budget_trimmed:") for x in out.required_information)
    # 依赖被清理为仅保留存活 id
    metrics = next(t for t in out.tasks if t.id == "financial_metrics")
    assert metrics.depends == ["financial_report"]


def test_gap_plan_does_not_raise_when_merged_over_budget():
    planner = StructuredPlanner(tool_whitelist=_TOOLS, max_tasks=8)
    existing_tasks = [_retrieval(f"old_{i}") for i in range(6)]
    existing = ResearchPlan(
        entity="贵州茅台",
        ticker="600519",
        period="2022-2024",
        tasks=existing_tasks,
    )
    gap = planner.build_gap_plan(
        query="分析贵州茅台",
        entity=EntityRef(name="贵州茅台", ticker="600519"),
        period=DateRange(start="2022", end="2024", label="2022-2024"),
        unanswered_aspects=[
            "competition",
            "business_quality",
            "risk",
            "growth",
            "valuation",
        ],
        existing=existing,
        replan_index=1,
    )
    assert len(gap.tasks) <= planner.max_tasks
    assert gap.tasks


@pytest.mark.asyncio
async def test_create_plan_truncates_fat_llm_plan():
    fat_tasks = []
    for i in range(10):
        fat_tasks.append(
            {
                "id": f"task_{i}",
                "type": "retrieval",
                "goal": f"g{i}",
                "depends": [],
                "required_tools": ["financial_retrieval"],
                "metrics": [],
                "retrieval_filters": {
                    "company": "贵州茅台",
                    "ticker": "600519",
                    "period": "2022-2024",
                },
                "completion_criteria": ["e"],
            }
        )
    # 塞入主链，确保裁剪后仍有价值任务
    fat_tasks[0]["id"] = "financial_report"
    fat_tasks[1] = {
        "id": "financial_metrics",
        "type": "calculation",
        "goal": "calc",
        "depends": ["financial_report"],
        "required_tools": ["financial_calculator"],
        "metrics": ["cagr"],
        "completion_criteria": ["c"],
    }
    payload = {
        "entity": "贵州茅台",
        "ticker": "600519",
        "period": "2022-2024",
        "tasks": fat_tasks,
    }
    router = FakeModelRouter(plan_override=payload)
    planner = StructuredPlanner(
        model_router=router, tool_whitelist=_TOOLS, max_tasks=8
    )
    plan = await planner.create_plan(
        query="分析贵州茅台未来三年投资价值",
        entity=EntityRef(name="贵州茅台", ticker="600519"),
        period=DateRange(start="2022", end="2024", label="2022-2024"),
        state={"query": "分析贵州茅台未来三年投资价值"},
    )
    assert len(plan.tasks) <= planner.max_tasks
    assert plan.tasks
