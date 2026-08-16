"""Phase1：Context-driven 链路（无 load_memory、IntentContext、多任务计划）。"""

from __future__ import annotations

import pytest
from agent_base.agent_core.context import RunContext
from agent_base.tools.executor import ToolExecutor

from financial_agent.context.context_builder import (
    build_intent_context,
    requirements_from_focus,
)
from financial_agent.agent.graph import build_financial_graph
from financial_agent.agent.nodes import FinancialNodeFactory
from financial_agent.evidence.schemas import DateRange, EntityRef
from financial_agent.executor.policy import DEFAULT_TOOL_WHITELIST
from financial_agent.memory.research_memory import ResearchMemoryStore
from financial_agent.planner.intent import infer_focus_areas
from financial_agent.planner.planner import StructuredPlanner
from financial_agent.tools import build_tool_registry


_TOOLS = set(DEFAULT_TOOL_WHITELIST)


def test_graph_has_no_load_memory_node():
    ctx = RunContext(tenant_id="t", user_id="u", permissions=["*"])
    graph = build_financial_graph(
        tool_executor=ToolExecutor(build_tool_registry()),
        run_context=ctx,
        planner=StructuredPlanner(tool_whitelist=_TOOLS),
        memory=ResearchMemoryStore(),
        tool_whitelist=_TOOLS,
    )
    # compiled graph nodes
    nodes = set(graph.get_graph().nodes)
    assert "load_memory" not in nodes
    assert "resolve_intent_entity" in nodes
    assert "create_plan" not in nodes
    assert "finalize_direct_answer" in nodes


def test_investment_value_requirements_flags():
    query = "分析贵州茅台未来三年投资价值"
    focus = infer_focus_areas(query)
    req = requirements_from_focus(focus, query=query)
    assert "valuation" in focus
    assert req.need_financial_statement is True
    assert req.need_valuation is True
    assert req.need_industry_analysis is True

    ic = build_intent_context(
        query=query,
        entities=[EntityRef(name="贵州茅台", ticker="600519", market="A-share")],
        analysis_period=DateRange(
            start="2022", end="2024", label="2022-2024", horizon="3y"
        ),
    )
    assert ic.intent.type == "investment_analysis"
    assert ic.intent.question_type == "investment_analysis"
    assert ic.research_requirements.need_financial_statement
    assert ic.research_requirements.need_valuation
    assert ic.research_requirements.need_industry_analysis
    assert ic.analysis_period.horizon == "3y"


def test_create_plan_emits_multi_tasks_with_tools_and_expected_output():
    planner = StructuredPlanner(tool_whitelist=_TOOLS)
    plan = planner.build_capability_driven_plan(
        query="分析贵州茅台未来三年投资价值",
        entity=EntityRef(name="贵州茅台", ticker="600519"),
        period=DateRange(start="2022", end="2024", label="2022-2024"),
        focus_areas=infer_focus_areas("分析贵州茅台未来三年投资价值"),
    )
    plan = planner._finalize_plan(plan)
    assert len(plan.tasks) >= 2
    assert plan.capability_plan
    assert plan.research_procedure
    step_ids = {
        t.procedure_step_id for t in plan.tasks if t.procedure_step_id
    }
    assert step_ids & {
        "historical_growth",
        "profitability",
        "valuation",
        "risk_analysis",
        "financial_quality",
        "business_overview",
    }
    for t in plan.tasks:
        assert t.task_id == t.id
        assert t.objective
        if t.method == "blocked_no_capability":
            continue
        assert t.required_tools or t.capability_id
        if t.type.value in {"calculation", "financial_analysis"}:
            assert t.expected_output or t.metrics or t.requirement_ids


@pytest.mark.asyncio
async def test_resolve_writes_intent_context_into_state_context(monkeypatch):
    from financial_agent.providers.ashare.entity_provider import AshareEntityProvider
    from financial_agent.tools.company_resolver import CompanyResolverTool
    from financial_agent.analysis import (
        AnalysisExecutor,
        FinancialExecutor,
        ResearchExecutor,
        ValuationExecutor,
    )
    from financial_agent.executor.engine import BoundedExecutionEngine

    provider = AshareEntityProvider()
    provider._loaded = True
    provider._by_code = {"600519": "贵州茅台"}
    provider._by_name = {"贵州茅台": "600519"}
    monkeypatch.setattr(provider, "_lookup_industry", lambda _c: "白酒")

    registry = build_tool_registry()
    registry._tools["company_resolver"] = CompanyResolverTool(entity_provider=provider)
    tex = ToolExecutor(registry)
    factory = FinancialNodeFactory(
        planner=StructuredPlanner(tool_whitelist=_TOOLS),
        engine=BoundedExecutionEngine(
            research=ResearchExecutor(tex),
            financial=FinancialExecutor(tex),
            valuation=ValuationExecutor(tex),
            analysis=AnalysisExecutor(),
            tool_whitelist=_TOOLS,
        ),
        memory=ResearchMemoryStore(),
        run_context=RunContext(tenant_id="t", user_id="u", permissions=["*"]),
        tool_executor=tex,
        available_tools=sorted(_TOOLS),
    )

    out = await factory.resolve_intent_entity(
        {
            "query": "分析贵州茅台未来三年投资价值",
            "warnings": [],
            "node_domain_status": {},
        }
    )
    assert out.get("entity_error") is None
    ctx = out.get("context") or {}
    ic = ctx.get("intent_context") or {}
    req = ic.get("research_requirements") or {}
    assert ic.get("intent", {}).get("type") == "investment_analysis"
    assert req.get("need_financial_statement") is True
    assert req.get("need_valuation") is True
    assert req.get("need_industry_analysis") is True
    assert out.get("entity", {}).get("ticker") == "600519"
    assert out.get("needs_research") is True
    assert len((out.get("plan") or {}).get("tasks") or []) >= 1


@pytest.mark.asyncio
async def test_create_plan_injects_agent_context_keys():
    from financial_agent.analysis import (
        AnalysisExecutor,
        FinancialExecutor,
        ResearchExecutor,
        ValuationExecutor,
    )
    from financial_agent.executor.engine import BoundedExecutionEngine

    registry = build_tool_registry()
    tex = ToolExecutor(registry)
    factory = FinancialNodeFactory(
        planner=StructuredPlanner(tool_whitelist=_TOOLS),
        engine=BoundedExecutionEngine(
            research=ResearchExecutor(tex),
            financial=FinancialExecutor(tex),
            valuation=ValuationExecutor(tex),
            analysis=AnalysisExecutor(),
            tool_whitelist=_TOOLS,
        ),
        memory=ResearchMemoryStore(),
        run_context=RunContext(tenant_id="t", user_id="u", permissions=["*"]),
        tool_executor=tex,
        available_tools=sorted(_TOOLS),
    )
    ic = build_intent_context(
        query="分析贵州茅台未来三年投资价值",
        entities=[EntityRef(name="贵州茅台", ticker="600519")],
        analysis_period=DateRange(start="2022", end="2024", label="2022-2024"),
    )
    out = await factory.create_plan(
        {
            "query": "分析贵州茅台未来三年投资价值",
            "entity": {"name": "贵州茅台", "ticker": "600519"},
            "analysis_period": {"start": "2022", "end": "2024", "label": "2022-2024"},
            "intent": {
                "kind": "investment_analysis",
                "focus_areas": ["valuation", "financials", "growth"],
            },
            "context": {"intent_context": ic.model_dump()},
            "warnings": [],
            "node_domain_status": {},
            "task_status": {},
            "metadata": {},
        }
    )
    ctx = out.get("context") or {}
    assert "memory_context" in ctx
    assert "tool_context" in ctx
    assert "retrieval_context" in ctx
    assert (ctx.get("tool_context") or {}).get("tools")
    plan = out.get("plan") or {}
    assert len(plan.get("tasks") or []) >= 3
    assert out.get("metadata", {}).get("llm_called") is False
