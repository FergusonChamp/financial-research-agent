"""完整功能 acceptance（非 live）：契约、Grounding、DAG、评测分层。"""

from __future__ import annotations

import pytest

from financial_agent.evaluation.metrics import evaluate_research_state
from financial_agent.evidence.schemas import ResearchPlan, ResearchTask, TaskType
from financial_agent.executor.capabilities import (
    normalize_metrics,
    supported_metrics_for,
)
from financial_agent.executor.router import route_task_type
from financial_agent.planner.validator import PlanValidationError, validate_plan


def test_capability_registry_covers_core_metrics():
    metrics = supported_metrics_for(TaskType.FINANCIAL_ANALYSIS)
    for m in ("revenue_growth", "cagr", "net_margin", "gross_margin", "roe"):
        assert m in metrics


def test_unsupported_metric_normalized_with_fallback():
    requested, unsupported = normalize_metrics(
        ["battery_gross_margin", "revenue_growth"],
        task_type=TaskType.FINANCIAL_ANALYSIS,
        fallback=["revenue_growth", "cagr", "net_margin"],
    )
    assert "battery_gross_margin" in unsupported
    assert "revenue_growth" in requested


def test_analysis_not_routed_to_valuation():
    assert route_task_type(TaskType.ANALYSIS) == "analysis"
    assert route_task_type(TaskType.VALUATION) == "valuation"


def test_validator_rewrites_unsupported_only_metrics_to_fallback():
    plan = ResearchPlan(
        entity="宁德时代",
        ticker="300750",
        tasks=[
            ResearchTask(
                id="financial_metrics",
                type=TaskType.FINANCIAL_ANALYSIS,
                goal="算电池毛利率",
                metrics=["battery_gross_margin"],
                required_tools=["financial_calculator"],
            )
        ],
        execution_order=["financial_metrics"],
    )
    out = validate_plan(plan)
    assert out.tasks[0].metrics
    assert "battery_gross_margin" not in out.tasks[0].metrics
    assert "revenue_growth" in out.tasks[0].metrics or "cagr" in out.tasks[0].metrics


def test_validator_rejects_empty_entity():
    plan = ResearchPlan(entity="", tasks=[
        ResearchTask(id="t1", type=TaskType.RESEARCH, goal="x")
    ])
    with pytest.raises(PlanValidationError):
        validate_plan(plan)


def test_evaluation_separates_link_and_correctness():
    state = {
        "claims": [
            {
                "id": "cl1",
                "text": "增长 20%",
                "evidence_ids": ["e1"],
                "calculation_ids": ["c1"],
                "claim_type": "numeric",
            }
        ],
        "evidence_ledger": [{"id": "e1"}],
        "calculations": [
            {
                "id": "c1",
                "metric": "revenue_growth",
                "value": 0.2,
            }
        ],
        "task_status": {"t1": "succeeded"},
        "verification": {"passed": True},
    }
    metrics = evaluate_research_state(state)
    assert metrics["calculation_link_accuracy"] == 1.0
    assert metrics["calculation_value_accuracy"] == 1.0
    assert metrics["research_correctness_proxy"] >= 0.8

    bad = dict(state)
    bad["claims"] = [
        {
            "id": "cl1",
            "text": "增长 50%",
            "evidence_ids": ["e1"],
            "calculation_ids": ["c1"],
            "claim_type": "numeric",
        }
    ]
    bad_metrics = evaluate_research_state(bad)
    assert bad_metrics["calculation_link_accuracy"] == 1.0
    assert bad_metrics["calculation_value_accuracy"] == 0.0
