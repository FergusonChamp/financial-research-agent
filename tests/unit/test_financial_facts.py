"""FinancialFact 与能力指标扩展。"""

from __future__ import annotations

from financial_agent.evidence.facts import FinancialFact, facts_to_metadata
from financial_agent.executor.capabilities import EXECUTABLE_METRICS, normalize_metrics
from financial_agent.evidence.schemas import TaskType


def test_facts_to_metadata():
    facts = [
        FinancialFact(
            id="f1",
            ticker="600519",
            company="贵州茅台",
            statement="income",
            field="revenue",
            period="2024",
            value=1700.0,
        ),
        FinancialFact(
            id="f2",
            ticker="600519",
            company="贵州茅台",
            statement="balance",
            field="equity",
            period="2024",
            value=2000.0,
        ),
    ]
    meta = facts_to_metadata(facts)
    assert meta["revenue"] == 1700.0
    assert meta["equity"] == 2000.0


def test_executable_metrics_include_health_and_cash():
    for m in ("roe", "roa", "debt_ratio", "ocf", "fcf", "gross_margin", "net_margin"):
        assert m in EXECUTABLE_METRICS
    norms, _ = normalize_metrics(
        ["roe", "debt_ratio", "free_cash_flow"],
        task_type=TaskType.FINANCIAL_ANALYSIS,
    )
    assert "roe" in norms
    assert "debt_ratio" in norms
    assert "fcf" in norms
