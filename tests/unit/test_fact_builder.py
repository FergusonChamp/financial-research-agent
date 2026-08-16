"""Evidence → FinancialFact 构建器。"""

from __future__ import annotations

from financial_agent.analysis.facts import evidence_to_facts, ensure_fact_table
from financial_agent.evidence.schemas import Evidence


def test_evidence_to_facts_from_structured_metadata():
    evidence = [
        Evidence(
            id="ev123",
            source="akshare://x",
            document="年报",
            period="2024",
            content="2024年营业收入1593亿元",
            metadata={
                "ticker": "600519",
                "company": "贵州茅台",
                "revenue": 1593.0,
                "provider": "akshare",
            },
        )
    ]
    facts = evidence_to_facts(evidence)
    assert facts
    revenue = next(f for f in facts if f.field == "revenue")
    assert revenue.value == 1593.0
    assert revenue.period == "2024"
    assert revenue.source_evidence_id == "ev123"


def test_ensure_fact_table_from_content_when_metadata_missing():
    evidence = [
        Evidence(
            id="ev_txt",
            source="x",
            document="摘要",
            period="2024",
            content="2024年营业总收入1593亿元，净利润800亿元",
            metadata={"ticker": "600519", "company": "贵州茅台"},
        )
    ]
    table = ensure_fact_table(evidence)
    assert len(table) >= 1
    metrics = {f.metric for f in table.list_facts()}
    assert "revenue" in metrics or "net_profit" in metrics
