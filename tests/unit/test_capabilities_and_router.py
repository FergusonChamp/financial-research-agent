"""Capability Registry / Router / FinancialExecutor metrics 回退。"""

from __future__ import annotations

import pytest

from financial_agent.analysis.analysis_executor import AnalysisExecutor
from financial_agent.analysis.financial_executor import FinancialExecutor
from financial_agent.evidence.schemas import Evidence, ResearchTask, TaskType
from financial_agent.executor.capabilities import normalize_metrics
from financial_agent.executor.router import route_task_type
from financial_agent.planner.planner import _normalize_plan_payload
from financial_agent.planner.validator import validate_plan
from financial_agent.evidence.schemas import ResearchPlan, ResearchTask as RT


def test_analysis_routes_to_analysis_not_valuation():
    assert route_task_type(TaskType.ANALYSIS) == "analysis"
    assert route_task_type(TaskType.VALUATION) == "valuation"
    assert route_task_type(TaskType.CALCULATION) == "financial"


def test_normalize_metrics_maps_aliases_and_fallback():
    norms, unsup = normalize_metrics(
        ["battery_gross_margin", "gross_profit_per_gwh", "revenue_cagr"],
        task_type=TaskType.CALCULATION,
    )
    assert "cagr" in norms
    assert "battery_gross_margin" in unsup
    assert norms  # fallback filled


@pytest.mark.asyncio
async def test_financial_executor_falls_back_from_unsupported_metrics():
    class _Calc:
        async def execute(self, name, args, ctx):
            from agent_base.tools.base import ToolResult
            from financial_agent.evidence.schemas import CalculationResult

            calc = CalculationResult(
                id="c1",
                metric=args["metric"],
                inputs=args["inputs"],
                formula="x",
                value=0.1,
                unit="ratio",
                source_evidence_ids=args.get("source_evidence_ids") or [],
            )
            return ToolResult(success=True, output={"calculation": calc.model_dump()})

    class _Wrap:
        async def execute(self, name, args, ctx):
            return await _Calc().execute(name, args, ctx)

    evidence = [
        Evidence(
            id=f"e{y}",
            source="akshare://x",
            document=f"{y}年报",
            period=str(y),
            content=f"{y}年营业总收入{100+y}亿元，净利润{10+y}亿元",
            metadata={"revenue": float(100 + y), "net_profit": float(10 + y), "provider": "akshare"},
        )
        for y in (2021, 2022, 2023, 2024)
    ]
    exe = FinancialExecutor(_Wrap(), allow_sample_fallback=False)
    task = ResearchTask(
        id="t2",
        type=TaskType.CALCULATION,
        goal="算盈利",
        metrics=["battery_gross_margin", "gross_profit_per_gwh"],
        required_tools=["financial_calculator"],
    )
    from agent_base.agent_core.context import RunContext

    result = await exe.execute(
        task,
        ctx=RunContext(tenant_id="t", user_id="u", session_id="s", permissions=["*"]),
        entity="宁德时代",
        ticker="300750",
        evidence=evidence,
    )
    assert result.success, result.error
    assert result.calculations
    assert any("unsupported_metric" in w for w in result.warnings)


@pytest.mark.asyncio
async def test_analysis_executor_does_not_need_price():
    exe = AnalysisExecutor()
    from agent_base.agent_core.context import RunContext

    result = await exe.execute(
        ResearchTask(id="a1", type=TaskType.ANALYSIS, goal="竞争格局"),
        ctx=RunContext(tenant_id="t", user_id="u", session_id="s", permissions=["*"]),
        entity="宁德时代",
        evidence=[
            Evidence(
                id="e1",
                source="cninfo",
                document="公告",
                content="公司动力电池市占率领先。",
            )
        ],
    )
    assert result.success
    assert result.claims


def test_normalize_plan_payload_fixes_period_and_metrics():
    data = _normalize_plan_payload(
        {
            "entity": "宁德时代",
            "period": {"start": "2021", "end": "2024", "label": "2021-2024"},
            "tasks": [
                {
                    "id": "t2",
                    "type": "calculation",
                    "goal": "x",
                    "metrics": ["battery_gross_margin"],
                    "completion_criteria": {"ok": True},
                    "required_tools": ["financial_calculator"],
                }
            ],
        }
    )
    assert data["period"] == "2021-2024"
    assert "battery_gross_margin" not in data["tasks"][0]["metrics"]
    assert isinstance(data["tasks"][0]["completion_criteria"], list)
    plan = ResearchPlan.model_validate(
        {
            "entity": "宁德时代",
            "period": data["period"],
            "tasks": [
                RT(
                    id="t2",
                    type=TaskType.CALCULATION,
                    goal="x",
                    metrics=data["tasks"][0]["metrics"],
                    required_tools=["financial_calculator"],
                    completion_criteria=data["tasks"][0]["completion_criteria"],
                )
            ],
        }
    )
    validated = validate_plan(plan)
    assert validated.tasks[0].metrics
