"""Tool whitelist / company_resolver 测试。"""

from __future__ import annotations

import pytest
from agent_base.agent_core.context import RunContext
from agent_base.tools.executor import ToolExecutor
from agent_base.tools.registry import ToolRegistry

from financial_agent.evidence.schemas import ResearchTask, TaskType
from financial_agent.executor.engine import BoundedExecutionEngine
from financial_agent.analysis import FinancialExecutor, ResearchExecutor, ValuationExecutor
from financial_agent.retrieval.rag_integration import build_inmemory_retriever_for_tests
from financial_agent.tools import build_tool_registry
from financial_agent.runner import _apply_whitelist


@pytest.mark.asyncio
async def test_whitelist_blocks_missing_tool():
    registry = build_tool_registry(retriever=build_inmemory_retriever_for_tests())
    # 故意不包含 financial_calculator
    filtered = _apply_whitelist(registry, ["company_resolver", "financial_retrieval"])
    executor = ToolExecutor(filtered)
    engine = BoundedExecutionEngine(
        research=ResearchExecutor(executor),
        financial=FinancialExecutor(executor, allow_sample_fallback=True),
        valuation=ValuationExecutor(executor, allow_sample_fallback=True),
        tool_whitelist={"company_resolver", "financial_retrieval"},
    )
    task = ResearchTask(
        id="financial_metrics",
        type=TaskType.CALCULATION,
        goal="calc",
        required_tools=["financial_calculator"],
    )
    result = await engine.execute_task(
        task,
        ctx=RunContext(permissions=["*"]),
        entity="贵州茅台",
        ticker="600519",
        period="2024",
        evidence_ids=[],
        evidence=[],
    )
    assert not result.success
    assert "白名单" in (result.error or "")


@pytest.mark.asyncio
async def test_company_resolver_tool_works():
    registry = build_tool_registry(retriever=build_inmemory_retriever_for_tests())
    executor = ToolExecutor(registry)
    result = await executor.execute(
        "company_resolver",
        {"query": "分析贵州茅台未来投资价值"},
        RunContext(permissions=["*"]),
    )
    assert result.success
    assert result.output["entity"]["name"] == "贵州茅台"
    assert result.output["entity"]["ticker"] == "600519"
