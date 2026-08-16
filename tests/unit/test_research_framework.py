"""Research Framework 维度模板测试。"""

from __future__ import annotations

from financial_agent.evidence.schemas import DateRange, EntityRef
from financial_agent.research.framework import (
    build_research_framework,
    framework_dimension_names,
)
from financial_agent.research.requirements import framework_to_requirements


def test_investment_value_framework_has_core_dimensions():
    fw = build_research_framework(
        query="分析贵州茅台未来投资价值",
        entities=[EntityRef(name="贵州茅台", ticker="600519")],
        period=DateRange(start="2020", end="2024", label="2020-2024"),
    )
    names = set(framework_dimension_names(fw))
    assert names >= {"growth", "profitability", "valuation", "risk"}
    assert fw.question_type == "company_investment_analysis"


def test_peer_comparison_framework_and_requirements():
    fw = build_research_framework(
        query="比较贵州茅台和五粮液近三年盈利能力差异",
        entities=[EntityRef(name="贵州茅台", ticker="600519")],
        compare_entities=[EntityRef(name="五粮液", ticker="000858")],
        period=DateRange(start="2022", end="2024", label="2022-2024"),
    )
    assert fw.question_type == "peer_comparison"
    schema = framework_to_requirements(fw)
    entities = {item.entity for item in schema.requirements if item.required}
    assert "600519" in entities
    assert "000858" in entities
    metrics = {
        item.metric for item in schema.requirements if item.required and item.metric
    }
    assert {"gross_margin", "net_margin", "roe"} <= metrics


def test_framework_not_company_specific():
    a = build_research_framework(
        query="分析宁德时代未来投资价值",
        entities=[EntityRef(name="宁德时代", ticker="300750")],
    )
    b = build_research_framework(
        query="分析招商银行未来投资价值",
        entities=[EntityRef(name="招商银行", ticker="600036")],
    )
    assert a.question_type == b.question_type == "company_investment_analysis"
    assert framework_dimension_names(a) == framework_dimension_names(b)
