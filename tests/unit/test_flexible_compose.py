"""灵活调研：focus 动态拼装与定性覆盖。"""

from __future__ import annotations

from financial_agent.research.procedure.compose import compose_steps_from_focus
from financial_agent.research.procedure.topic_coverage import (
    evidence_covers_topics,
    topics_for_step,
)


def test_compose_risk_focus_includes_risk_step():
    steps = compose_steps_from_focus(focus_areas=["risk"])
    ids = {s.id for s in steps}
    assert "risk_analysis" in ids
    risk = next(s for s in steps if s.id == "risk_analysis")
    assert risk.priority == "must"


def test_compose_risk_ignores_unrelated_financial_metric_keys():
    """纯 risk 焦点不被 schema 里残留的 pe/revenue 等拖成财务两步。"""
    steps = compose_steps_from_focus(
        focus_areas=["risk"],
        requirement_keys=["risk", "policy", "revenue", "pe", "gross_margin", "competition"],
    )
    ids = {s.id for s in steps}
    assert ids == {"risk_analysis"}


def test_compose_valuation_growth_without_investment_qtype():
    steps = compose_steps_from_focus(focus_areas=["valuation", "growth"])
    ids = {s.id for s in steps}
    assert "valuation" in ids
    assert "historical_growth" in ids


def test_build_procedure_risk_focus_not_financials_only():
    from financial_agent.research.capabilities.schema import CapabilityPlan
    from financial_agent.research.procedure.builder import build_research_procedure
    from financial_agent.research.requirements import RequirementItem, RequirementSchema

    schema = RequirementSchema(
        question_type="financials_analysis",  # 故意用旧默认题型
        research_question="maotai risk",
        requirements=[
            RequirementItem(
                id="req_risk",
                entity="600519",
                topic="risk",
                required=True,
                requirement_type="research_topic",
            )
        ],
    )
    proc = build_research_procedure(
        {"question_type": "financials_analysis", "research_question": "risk"},
        schema,
        CapabilityPlan(),
        focus_areas=["risk"],
    )
    ids = {s.id for s in proc.steps}
    assert "risk_analysis" in ids
    assert not ids <= {"historical_growth", "financial_quality"}


def test_topic_coverage_requires_substance():
    topics = topics_for_step(step_id="risk_analysis", input_requirements=["risk"])
    assert "risk" in topics
    thin = [{"content": "annual report title only", "metadata": {"topic": "risk"}}]
    body = (
        "\u516c\u53f8\u9762\u4e34\u7684\u4e3b\u8981\u98ce\u9669\u5305\u62ec\u6e20\u9053"
        "\u5e93\u5b58\u4e0e\u76d1\u7ba1\u5408\u89c4\u98ce\u9669\uff0c\u4ee5\u53ca\u884c"
        "\u4e1a\u653f\u7b56\u53d8\u5316\u5e26\u6765\u7684\u4e0d\u786e\u5b9a\u6027\u3002"
    ) * 3
    rich = [{"content": body, "metadata": {"topic": "risk"}}]
    assert evidence_covers_topics(thin, topics) is False
    assert evidence_covers_topics(rich, topics) is True
