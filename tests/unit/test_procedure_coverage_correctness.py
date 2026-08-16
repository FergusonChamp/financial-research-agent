"""Procedure coverage period-aware + gap fold-in 单测。"""

from __future__ import annotations

from financial_agent.agent.report import generate_report
from financial_agent.evidence.schemas import (
    Claim,
    DateRange,
    EntityRef,
    Evidence,
    ResearchPlan,
    TaskStatus,
)
from financial_agent.research.capabilities import resolve_capability_plan
from financial_agent.research.framework import build_research_framework
from financial_agent.research.procedure import (
    ResearchProcedure,
    ResearchStep,
    audit_procedure_completion,
    build_research_procedure,
    step_method_task_id,
    step_task_id,
)
from financial_agent.research.requirements import (
    RequirementItem,
    RequirementSchema,
    framework_to_requirements,
)


def test_period_aware_coverage_partial_when_year_missing():
    step = ResearchStep(
        id="profitability",
        name="Profitability",
        objective="盈利",
        capability_id="financial_metric_retrieval",
        research_methods=["metric_collection"],
        required_capabilities=["financial_metric_retrieval"],
        requirement_ids=["600519.roe.2023-2024"],
        input_requirements=["roe"],
        required=True,
        status="pending",
    )
    proc = ResearchProcedure(
        question_type="profitability_analysis",
        steps=[step],
        execution_order=["profitability"],
        coverage_requirements=["600519.roe.2023-2024"],
    )
    schema = RequirementSchema(
        question_type="profitability_analysis",
        research_question="roe",
        requirements=[
            RequirementItem(
                id="600519.roe.2023-2024",
                entity="600519",
                metric="roe",
                periods=["2023", "2024"],
                required=True,
            )
        ],
    )
    facts = [
        {
            "ticker": "600519",
            "metric": "roe",
            "period": "2023",
            "value": 0.3,
        }
    ]
    task_status = {step_task_id("profitability"): TaskStatus.SUCCEEDED.value}
    cov = audit_procedure_completion(
        proc,
        task_status=task_status,
        requirement_schema=schema,
        facts=facts,
    )
    assert cov.procedure_completion["profitability"] == "partial"
    assert cov.critical_incomplete is True
    assert "600519.roe.2023-2024" in cov.missing_requirements


def test_gap_success_folds_into_method_completion():
    step = ResearchStep(
        id="profitability",
        name="Profitability",
        objective="盈利",
        capability_id="financial_metric_retrieval",
        research_methods=["metric_collection", "margin_analysis"],
        required_capabilities=[
            "financial_metric_retrieval",
            "financial_metric_calculation",
        ],
        requirement_ids=["600519.roe.2024"],
        input_requirements=["roe"],
        required=True,
        status="pending",
    )
    proc = ResearchProcedure(
        question_type="profitability_analysis",
        steps=[step],
        execution_order=["profitability"],
        coverage_requirements=["600519.roe.2024"],
    )
    schema = RequirementSchema(
        question_type="profitability_analysis",
        research_question="roe",
        requirements=[
            RequirementItem(
                id="600519.roe.2024",
                entity="600519",
                metric="roe",
                periods=["2024"],
                required=True,
            )
        ],
    )
    collection = step_method_task_id("profitability", "metric_collection")
    analysis = step_method_task_id("profitability", "margin_analysis")
    task_status = {
        collection: TaskStatus.PENDING.value,
        analysis: TaskStatus.PENDING.value,
        "gap_profitability__metric_collection_r1": TaskStatus.SUCCEEDED.value,
        "gap_profitability__margin_analysis_r1": TaskStatus.SUCCEEDED.value,
    }
    facts = [
        {"ticker": "600519", "metric": "roe", "period": "2024", "value": 0.31}
    ]
    cov = audit_procedure_completion(
        proc,
        task_status=task_status,
        requirement_schema=schema,
        facts=facts,
    )
    assert cov.step_methods["profitability"]["metric_collection"] == "completed"
    assert cov.step_methods["profitability"]["margin_analysis"] == "completed"
    assert cov.procedure_completion["profitability"] == "completed"
    assert cov.critical_incomplete is False


def test_procedure_driven_report_sections():
    fw = build_research_framework(
        query="分析贵州茅台未来投资价值",
        entities=[EntityRef(name="贵州茅台", ticker="600519")],
        period=DateRange(start="2022", end="2024", label="2022-2024"),
        focus_areas=["valuation", "growth", "profitability", "risk"],
    )
    schema = framework_to_requirements(fw)
    cap, schema = resolve_capability_plan(schema)
    proc = build_research_procedure(fw, schema, cap)
    plan = ResearchPlan(
        entity="贵州茅台",
        ticker="600519",
        period="2022-2024",
        research_procedure=proc.model_dump(),
        tasks=[],
    )
    claims = [
        Claim(
            id="c1",
            text="贵州茅台 的 roe 为 31.00%（期间 2024）",
            claim_type="numeric",
            metadata={
                "metric": "roe",
                "period": "2024",
                "procedure_step_id": "profitability",
            },
        ),
        Claim(
            id="c2",
            text="贵州茅台 的 pe 为 28.00x（期间 2024）",
            claim_type="numeric",
            metadata={
                "metric": "pe",
                "period": "2024",
                "procedure_step_id": "valuation",
            },
        ),
    ]
    report = generate_report(
        plan=plan,
        claims=claims,
        evidence=[
            Evidence(
                id="e1",
                content="roe",
                source="test",
                document="test_doc",
                score=0.9,
            )
        ],
        calculations=[],
        user_query="分析贵州茅台未来投资价值",
        intent={"focus_areas": ["valuation", "growth", "profitability", "risk"]},
        research_procedure=proc.model_dump(),
    )
    section_ids = {s.id for s in report.sections}
    assert "answer" in section_ids
    assert "profitability" in section_ids
    assert "valuation" in section_ids
    profit = next(s for s in report.sections if s.id == "profitability")
    assert "c1" in profit.claims
