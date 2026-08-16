"""Calculator 输入必须来自 Fact，而非 Evidence.content。"""

from __future__ import annotations

import pytest
from agent_base.agent_core.context import RunContext
from agent_base.tools.executor import ToolExecutor

from financial_agent.analysis.financial_executor import FinancialExecutor
from financial_agent.evidence.schemas import Evidence, ResearchTask, TaskType
from financial_agent.tools import build_tool_registry


@pytest.mark.asyncio
async def test_calculator_uses_facts_even_if_content_polluted():
    evidence = [
        Evidence(
            id="e22",
            source="akshare://x",
            document="2022",
            period="2022",
            content="这段文本写了错误数字99999亿元，不应被计算使用",
            metadata={
                "ticker": "300750",
                "company": "宁德时代",
                "revenue": 100.0,
                "net_profit": 10.0,
                "provider": "akshare",
            },
        ),
        Evidence(
            id="e23",
            source="akshare://x",
            document="2023",
            period="2023",
            content="错误数字88888",
            metadata={
                "ticker": "300750",
                "company": "宁德时代",
                "revenue": 120.0,
                "net_profit": 12.0,
                "provider": "akshare",
            },
        ),
    ]
    exe = FinancialExecutor(ToolExecutor(build_tool_registry()))
    result = await exe.execute(
        ResearchTask(
            id="t1",
            type=TaskType.CALCULATION,
            goal="增长",
            metrics=["revenue_growth"],
        ),
        ctx=RunContext(tenant_id="t", user_id="u", session_id="s", permissions=["*"]),
        entity="宁德时代",
        ticker="300750",
        evidence=evidence,
    )
    assert result.success
    growth = next(c for c in result.calculations if c.metric == "revenue_growth")
    assert abs(growth.value - 0.2) < 1e-6


@pytest.mark.asyncio
async def test_calculator_fails_without_facts():
    evidence = [
        Evidence(
            id="e1",
            source="x",
            document="空",
            period="2023",
            content="没有任何可解析数字",
            metadata={"ticker": "300750", "company": "宁德时代"},
        )
    ]
    exe = FinancialExecutor(
        ToolExecutor(build_tool_registry()), allow_sample_fallback=False
    )
    result = await exe.execute(
        ResearchTask(
            id="t2",
            type=TaskType.CALCULATION,
            goal="增长",
            metrics=["revenue_growth", "cagr"],
        ),
        ctx=RunContext(tenant_id="t", user_id="u", session_id="s", permissions=["*"]),
        entity="宁德时代",
        ticker="300750",
        evidence=evidence,
    )
    assert result.success is False
