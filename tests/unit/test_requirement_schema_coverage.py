"""RequirementSchema 覆盖审计：缺字段不得判 complete。"""

from __future__ import annotations

from financial_agent.evidence.schemas import DateRange, EntityRef, Evidence
from financial_agent.research.framework import build_research_framework
from financial_agent.research.requirements import framework_to_requirements
from financial_agent.verification.evidence_completeness import audit_requirement_schema


def test_missing_roe_not_complete_success():
    fw = build_research_framework(
        query="比较贵州茅台和五粮液盈利能力",
        entities=[EntityRef(name="贵州茅台", ticker="600519")],
        compare_entities=[EntityRef(name="五粮液", ticker="000858")],
        period=DateRange(start="2023", end="2023", label="2023"),
    )
    schema = framework_to_requirements(fw)
    evidence = [
        Evidence(
            id="e1",
            source="akshare://x",
            document="茅台",
            period="2023",
            content="x",
            metadata={
                "ticker": "600519",
                "company": "贵州茅台",
                "revenue": 100,
                "net_profit": 50,
                "gross_profit": 90,
                "equity": 200,
            },
        ),
        Evidence(
            id="e2",
            source="akshare://x",
            document="五粮液",
            period="2023",
            content="x",
            metadata={
                "ticker": "000858",
                "company": "五粮液",
                "subject_ticker": "000858",
                "subject_company": "五粮液",
                "revenue": 80,
                "net_profit": 30,
                # 缺 equity → ROE 依赖不满足
                "gross_profit": 50,
            },
        ),
    ]
    result = audit_requirement_schema(schema, evidence, [])
    assert result.coverage.complete is False
    labels = [
        f"{m.ticker}.{m.metric}" for m in result.missing_fields if m.metric and m.ticker
    ]
    assert any(label.endswith(".roe") for label in labels)
