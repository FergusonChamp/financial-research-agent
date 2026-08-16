"""财务计算器测试。"""

from __future__ import annotations

import pytest
from agent_base.agent_core.context import RunContext

from financial_agent.tools.financial_calculator import (
    FinancialCalculatorTool,
    cagr,
    margin,
    pe_ratio,
    revenue_growth,
)


def test_pure_functions():
    assert abs(revenue_growth(120, 100) - 0.2) < 1e-9
    assert abs(cagr(100, 121, 2) - 0.1) < 1e-9
    assert abs(margin(20, 100) - 0.2) < 1e-9
    assert abs(pe_ratio(20, 2) - 10) < 1e-9


@pytest.mark.asyncio
async def test_calculator_tool():
    tool = FinancialCalculatorTool()
    ctx = RunContext(tenant_id="t", user_id="u", permissions=["*"])
    result = await tool.ainvoke(
        {
            "metric": "revenue_growth",
            "inputs": {"current": 1741.4, "previous": 1505.6},
            "period": "2023-2024",
            "source_evidence_ids": ["ev1"],
        },
        ctx,
    )
    assert result.success
    calc = result.output["calculation"]
    assert calc["metric"] == "revenue_growth"
    assert calc["source_evidence_ids"] == ["ev1"]
    assert calc["value"] > 0
