"""结构化研究需求与证据完整性审计。"""

from __future__ import annotations

import pytest

from financial_agent.evidence.schemas import ResearchRequirement
from financial_agent.planner.intent import build_research_requirement
from financial_agent.verification.answerability import assess_answerability
from financial_agent.verification.evidence_completeness import (
    audit_evidence_completeness,
)


def _requirement(**updates):
    data = {
        "entities": [{"name": "甲公司", "ticker": "000001"}],
        "tickers": ["000001"],
        "topics": ["growth"],
        "required_metrics": ["revenue_growth"],
        "periods": ["2024"],
        "comparison_dimensions": [],
        "required_sources": [],
    }
    data.update(updates)
    return ResearchRequirement.model_validate(data)


def test_requirement_normalizes_capability_aliases():
    req = build_research_requirement(
        query="比较甲公司与乙公司的 sales_growth、净利率和PE",
        entities=[{"name": "甲公司", "ticker": "000001"}],
        compare_entities=[{"name": "乙公司", "ticker": "000002"}],
        period={"start": "2023", "end": "2024"},
        focus_areas=["growth", "profitability", "valuation", "peer_comparison"],
    )
    assert "revenue_growth" in req.required_metrics
    assert "net_margin" in req.required_metrics
    assert "pe" in req.required_metrics
    assert "sales_growth" not in req.required_metrics
    assert req.periods == ["2023", "2024"]
    assert req.tickers == ["000001", "000002"]


@pytest.mark.parametrize(
    ("requirement", "evidence", "expected"),
    [
        (
            _requirement(required_sources=["annual_report"]),
            [
                {
                    "source": "news",
                    "period": "2024",
                    "metadata": {"revenue": 10},
                }
            ],
            "missing_source",
        ),
        (
            _requirement(required_metrics=["net_margin"]),
            [{"period": "2024", "metadata": {"revenue": 10}}],
            "missing_metric",
        ),
        (
            _requirement(required_metrics=["net_margin"]),
            [
                {
                    "period": "2023",
                    "metadata": {"revenue": 10, "net_profit": 1},
                }
            ],
            "missing_period",
        ),
        (
            _requirement(
                entities=[
                    {"name": "甲公司", "ticker": "000001"},
                    {"name": "乙公司", "ticker": "000002"},
                ]
            ),
            [
                {
                    "document": "甲公司年报",
                    "period": "2024",
                    "metadata": {"company": "甲公司", "revenue": 10},
                }
            ],
            "missing_peer",
        ),
        (
            _requirement(),
            [{"period": "2024", "metadata": {"revenue": 10}}],
            "insufficient_history",
        ),
    ],
)
def test_completeness_reports_supported_gap_codes(requirement, evidence, expected):
    result = audit_evidence_completeness(requirement, evidence)
    assert expected in {item.code for item in result.missing_fields}
    assert not result.coverage.complete


def test_complete_coverage_and_answerability_are_combined():
    req = _requirement(periods=["2023", "2024"])
    complete = audit_evidence_completeness(
        req,
        [
            {"period": "2023", "metadata": {"revenue": 10}},
            {"period": "2024", "metadata": {"revenue": 12}},
        ],
    )
    assert complete.coverage.complete
    assert complete.coverage.ratio == 1.0

    incomplete = audit_evidence_completeness(
        req,
        [{"period": "2024", "metadata": {"revenue": 12}}],
    ).model_dump()
    answerability = assess_answerability(
        query="分析增长",
        intent={"focus_areas": ["growth"]},
        report={"executive_summary": "营收增长，CAGR 表现良好"},
        evidence=[{"content": "营收增长", "document": "年报"}],
        calculations=[{"metric": "revenue_growth", "formula": "x"}],
        coverage=incomplete,
    )
    assert not answerability.answered
    assert "growth" in answerability.unanswered_aspects
