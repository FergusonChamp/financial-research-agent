"""多轮代词实体回退测试。"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from agent_base.agent_core.context import RunContext
from agent_base.tools.base import ToolResult
from agent_base.tools.executor import ToolExecutor
from agent_base.tools.registry import ToolRegistry

from financial_agent.agent.nodes import FinancialNodeFactory
from financial_agent.executor.engine import BoundedExecutionEngine
from financial_agent.memory.research_memory import ResearchMemoryStore
from financial_agent.planner.entity_resolve import (
    looks_like_pronoun_followup,
    seed_entity_usable,
)
from financial_agent.planner.planner import StructuredPlanner
from financial_agent.providers.ashare.entity_provider import AshareEntityProvider
from financial_agent.providers.ashare.errors import EntityNotFoundError
from financial_agent.tools.company_resolver import CompanyResolverTool


def test_pronoun_followup_detected():
    assert looks_like_pronoun_followup("它的毛利率如何？")
    assert looks_like_pronoun_followup("进一步分析它未来盈利增长是否可持续")
    assert not looks_like_pronoun_followup("分析贵州茅台的毛利率")
    assert not looks_like_pronoun_followup("分析600519投资价值")


def test_seed_entity_usable():
    assert seed_entity_usable({"name": "贵州茅台", "ticker": "600519"})
    assert not seed_entity_usable({"name": None, "ticker": None})
    assert not seed_entity_usable({"name": "未知公司", "ticker": None})


def test_entity_provider_rejects_pronoun_fragment():
    provider = AshareEntityProvider()
    provider._by_name = {"贵州茅台": "600519"}
    provider._by_code = {"600519": "贵州茅台"}
    with pytest.raises(EntityNotFoundError):
        provider.resolve("它的毛利率如何？")


@pytest.mark.asyncio
async def test_resolve_node_reuses_seed_for_pronoun():
    class _FailResolver(CompanyResolverTool):
        async def ainvoke(self, args, ctx):
            return ToolResult(success=False, error="should_not_be_needed")

    registry = ToolRegistry()
    registry.register(_FailResolver())
    ctx = RunContext(
        tenant_id="t", user_id="u", session_id="s", permissions=["*"]
    )
    planner = StructuredPlanner(model_router=None)
    engine = MagicMock(spec=BoundedExecutionEngine)
    factory = FinancialNodeFactory(
        planner=planner,
        engine=engine,
        memory=ResearchMemoryStore(),
        run_context=ctx,
        tool_executor=ToolExecutor(registry),
    )
    out = await factory.resolve_intent_entity(
        {
            "query": "它的毛利率如何？",
            "entity": {"name": "贵州茅台", "ticker": "600519"},
            "node_domain_status": {},
            "warnings": [],
        }
    )
    assert out.get("entity_error") is None
    assert out["entity"]["ticker"] == "600519"
    assert out["node_domain_status"]["resolve_entity"] == "done"
    assert "entity_from_session_seed" in (out.get("warnings") or [])
