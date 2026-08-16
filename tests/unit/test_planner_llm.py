"""LLM Structured Planner 测试。"""

from __future__ import annotations

import pytest

from financial_agent.evidence.schemas import DateRange, EntityRef, MemorySummary
from financial_agent.llm.fake_router import FakeModelRouter
from financial_agent.planner.planner import StructuredPlanner


@pytest.mark.asyncio
async def test_fake_router_drives_different_tasks():
    router = FakeModelRouter()
    planner = StructuredPlanner(
        model_router=router,
        tool_whitelist={
            "financial_retrieval",
            "financial_calculator",
            "company_resolver",
            "financial_data",
        },
    )
    entity = EntityRef(name="贵州茅台", ticker="600519")
    period = DateRange(start="2021", end="2024", label="2021-2024")
    full = await planner.create_plan(
        query="分析贵州茅台未来投资价值",
        entity=entity,
        period=period,
        state={"query": "分析贵州茅台未来投资价值"},
    )
    assert any(
        t.capability_id == "valuation_snapshot" or t.type.value == "valuation"
        for t in full.tasks
    )
    assert router.calls
    messages = router.calls[0]
    assert [message.role.value for message in messages] == ["system", "user"]
    assert "金融研究规划 Agent" in str(messages[0].content)
    assert "[input:question]" in str(messages[1].content)
    assert "[system:" not in str(messages[1].content)
    assert "evidence_ledger" not in str(messages[1].content)

    slim = await planner.create_plan(
        query="只要财务 跳过估值 分析贵州茅台",
        entity=entity,
        period=period,
        state={"query": "只要财务 跳过估值 分析贵州茅台"},
    )
    assert all(
        t.capability_id != "valuation_snapshot" and t.type.value != "valuation"
        for t in slim.tasks
    )
    assert len(slim.tasks) >= 1


@pytest.mark.asyncio
async def test_memory_preferred_metrics_affect_fallback_plan():
    planner = StructuredPlanner(
        model_router=None,
        tool_whitelist={
            "financial_retrieval",
            "financial_calculator",
            "company_resolver",
            "financial_data",
        },
    )
    memory = MemorySummary(
        preferences=["关注成长"],
        preferred_metrics=["revenue_growth", "cagr"],
    )
    plan = planner.build_default_plan(
        query="分析贵州茅台",
        entity=EntityRef(name="贵州茅台", ticker="600519"),
        period=DateRange(label="2021-2024", start="2021", end="2024"),
        memory=memory,
    )
    fin = next(t for t in plan.tasks if t.id == "financial_metrics")
    assert "revenue_growth" in fin.metrics
    assert "cagr" in fin.metrics
