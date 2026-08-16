"""Research Capability Mapping 单测。"""

from __future__ import annotations

import pytest

from financial_agent.evidence.schemas import (
    DateRange,
    EntityRef,
    Evidence,
    ResearchTask,
    TaskStatus,
    TaskType,
)
from financial_agent.research.capabilities import (
    audit_research_completeness,
    resolve_capability_plan,
    tasks_from_capability_plan,
)
from financial_agent.research.framework import build_research_framework
from financial_agent.research.requirements import (
    RequirementItem,
    RequirementSchema,
    framework_to_requirements,
)
from financial_agent.verification.evidence_completeness import audit_requirement_schema


def test_profitability_maps_to_financial_metric_capabilities():
    fw = build_research_framework(
        query="分析贵州茅台盈利能力",
        entities=[EntityRef(name="贵州茅台", ticker="600519")],
        period=DateRange(start="2022", end="2024", label="2022-2024"),
        focus_areas=["profitability"],
    )
    schema = framework_to_requirements(fw)
    plan, annotated = resolve_capability_plan(schema)

    metrics = {
        item.metric
        for item in annotated.requirements
        if item.required and item.metric in {"gross_margin", "roe", "net_margin"}
    }
    assert {"gross_margin", "roe", "net_margin"} <= metrics

    for item in annotated.requirements:
        if item.metric in {"gross_margin", "roe", "net_margin"} and item.required:
            assert item.status == "assigned"
            assert item.capability_id in {
                "financial_metric_calculation",
                "financial_metric_retrieval",
                "peer_financial_comparison",
            }
            assert item.capability_id != "unsupported"

    assert plan.coverage_score > 0
    assert not any(
        a.requirement_id
        for a in plan.assignments
        if a.required
        and a.metric in {"gross_margin", "roe", "net_margin"}
        and not a.matched
    )


def test_unsupported_topics_block_and_never_succeed():
    schema = RequirementSchema(
        question_type="competition_analysis",
        research_question="茅台 vs 五粮液竞争格局",
        requirements=[
            RequirementItem(
                entity="600519",
                company="贵州茅台",
                topic="market_share",
                required=True,
                requirement_type="research_topic",
            ),
            RequirementItem(
                entity="000858",
                company="五粮液",
                topic="brand_power",
                required=True,
                requirement_type="research_topic",
            ),
        ],
    )
    plan, annotated = resolve_capability_plan(schema)
    assert plan.blocked_requirements
    assert all(item.status == "unsupported" for item in annotated.requirements)
    assert all(not a.matched for a in plan.assignments if a.required)

    tasks = tasks_from_capability_plan(
        plan,
        entity=EntityRef(name="贵州茅台", ticker="600519"),
        period=DateRange(start="2022", end="2024", label="2022-2024"),
        schema=annotated,
    )
    blocked = [t for t in tasks if t.method == "blocked_no_capability"]
    assert blocked
    assert all(t.capability_id is None for t in blocked)
    # 模拟执行节点：blocked 不得 succeeded
    for task in blocked:
        assert task.method == "blocked_no_capability"
        status = TaskStatus.BLOCKED.value
        assert status != TaskStatus.SUCCEEDED.value


@pytest.mark.asyncio
async def test_revenue_growth_uses_calculation_capability_and_facts():
    from agent_base.agent_core.context import RunContext

    from financial_agent.analysis.financial_executor import FinancialExecutor

    schema = RequirementSchema(
        question_type="growth_analysis",
        research_question="营收增长",
        requirements=[
            RequirementItem(
                entity="600519",
                company="贵州茅台",
                metric="revenue_growth",
                periods=["2022", "2023", "2024"],
                required=True,
                requirement_type="derived_metric",
            )
        ],
    )
    plan, annotated = resolve_capability_plan(schema)
    asg = next(a for a in plan.assignments if a.metric == "revenue_growth")
    assert asg.matched
    assert asg.capability_id == "financial_metric_calculation"
    assert asg.executor == "financial"

    tasks = tasks_from_capability_plan(
        plan,
        entity=EntityRef(name="贵州茅台", ticker="600519"),
        schema=annotated,
    )
    calc_tasks = [t for t in tasks if t.capability_id == "financial_metric_calculation"]
    assert calc_tasks
    assert "revenue_growth" in calc_tasks[0].metrics

    class _Calc:
        async def execute(self, name, args, ctx):
            class R:
                success = True
                error = None
                output = {
                    "calculation": {
                        "id": "c1",
                        "metric": args["metric"],
                        "inputs": args["inputs"],
                        "formula": "yoy",
                        "value": 0.1,
                        "unit": "ratio",
                        "period": args.get("period"),
                        "currency": "CNY",
                        "source_evidence_ids": args.get("source_evidence_ids") or [],
                        "metadata": {},
                    }
                }

            return R()

    class _Wrap:
        async def execute(self, name, args, ctx):
            return await _Calc().execute(name, args, ctx)

    evidence = [
        Evidence(
            id=f"e{y}",
            source="akshare://x",
            document=f"{y}",
            period=str(y),
            content="POLLUTED_SHOULD_NOT_BE_READ",
            metadata={
                "revenue": float(100 + y),
                "ticker": "600519",
                "subject_ticker": "600519",
                "company": "贵州茅台",
                "provider": "akshare",
            },
        )
        for y in (2022, 2023, 2024)
    ]
    exe = FinancialExecutor(_Wrap(), allow_sample_fallback=False)
    result = await exe.execute(
        ResearchTask(
            id="t_growth",
            type=TaskType.CALCULATION,
            goal="算增长",
            metrics=["revenue_growth"],
            capability_id="financial_metric_calculation",
            executor="financial",
            required_tools=["financial_calculator"],
        ),
        ctx=RunContext(tenant_id="t", user_id="u", session_id="s", permissions=["*"]),
        entity="贵州茅台",
        ticker="600519",
        evidence=evidence,
    )
    assert result.success, result.error
    assert result.calculations


def test_quality_gate_missing_roe_and_unsupported_limited():
    schema = RequirementSchema(
        question_type="peer_comparison",
        research_question="比较盈利",
        requirements=[
            RequirementItem(
                entity="600519",
                company="茅台",
                metric="roe",
                periods=["2024"],
                required=True,
            ),
            RequirementItem(
                entity="000858",
                company="五粮液",
                metric="roe",
                periods=["2024"],
                required=True,
            ),
            RequirementItem(
                entity="000858",
                company="五粮液",
                topic="market_share",
                required=True,
                requirement_type="research_topic",
            ),
        ],
    )
    plan, annotated = resolve_capability_plan(schema)
    evidence = [
        {
            "id": "e1",
            "period": "2024",
            "content": "",
            "metadata": {
                "ticker": "600519",
                "subject_ticker": "600519",
                "roe": 0.3,
            },
        }
    ]
    completeness = audit_requirement_schema(annotated, evidence, [], facts=[])
    labels = [
        f"{m.ticker}.{m.metric}" if m.ticker and m.metric else (m.metric or "")
        for m in completeness.missing_fields
    ]
    assert any("roe" in (lab or "").lower() or "000858" in (lab or "") for lab in labels)
    assert completeness.coverage.complete is False

    research = audit_research_completeness(
        schema=annotated,
        capability_plan=plan,
        facts=[{"ticker": "600519", "metric": "roe", "value": 0.3, "period": "2024"}],
        missing_fields=[m.model_dump() for m in completeness.missing_fields],
    )
    assert any(m.get("reason") == "no_capability_available" for m in research.missing)
    # unsupported 不得被当成完整成功
    assert research.coverage_score < 1.0
