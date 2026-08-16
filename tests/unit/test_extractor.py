"""Evidence 抽取测试。"""

from __future__ import annotations

from financial_agent.analysis.financial_extractor import (
    extract_metrics_from_evidence,
    series_by_metric,
)
from financial_agent.evidence.schemas import Evidence


def test_extract_revenue_and_profit():
    evidence = [
        Evidence(
            id="e2024",
            source="s",
            document="ar2024",
            period="2024",
            content="2024年，公司实现营业总收入1741.44亿元；净利润862.28亿元",
        ),
        Evidence(
            id="e2023",
            source="s",
            document="ar2023",
            period="2023",
            content="2023年，公司实现营业总收入1505.60亿元；净利润747.34亿元",
        ),
    ]
    metrics = extract_metrics_from_evidence(evidence)
    revenues = series_by_metric(metrics, "revenue")
    assert len(revenues) >= 2
    assert revenues[-1].value == 1741.44
    assert revenues[-1].source_evidence_id == "e2024"
