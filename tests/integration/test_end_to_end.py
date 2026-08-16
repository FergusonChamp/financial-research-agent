"""端到端：贵州茅台研究（依赖真实 A 股网络，标记 live）。"""

from __future__ import annotations

import pytest
from agent_base.agent_core.config import AgentConfig
from agent_base.agent_core.context import RunContext
from agent_base.agent_core.metadata import AgentMetadata
from agent_base.tools.executor import ToolExecutor
from agent_base.tracing import TraceCollector

from financial_agent.agent.financial_agent import FinancialResearchAgent
from financial_agent.evaluation.metrics import evaluate_research_state
from financial_agent.executor.policy import DEFAULT_TOOL_WHITELIST
from financial_agent.llm.fake_router import FakeModelRouter
from financial_agent.planner.planner import StructuredPlanner
from financial_agent.retrieval.rag_integration import build_default_retriever
from financial_agent.tools import build_tool_registry


@pytest.mark.live
@pytest.mark.asyncio
async def test_moutai_research_e2e():
    ctx = RunContext(
        tenant_id="local",
        user_id="tester",
        session_id="s1",
        permissions=["*"],
    )
    retriever = build_default_retriever()
    assert not retriever.is_inmemory
    registry = build_tool_registry(retriever=retriever)
    executor = ToolExecutor(registry)
    trace = TraceCollector()
    router = FakeModelRouter()
    whitelist = set(DEFAULT_TOOL_WHITELIST)
    planner = StructuredPlanner(model_router=router, tool_whitelist=whitelist)
    agent = FinancialResearchAgent(
        AgentMetadata(
            id="financial-research",
            name="Financial Research Agent",
            version="0.1.0",
        ),
        AgentConfig(model_alias="chat.default"),
        tool_executor=executor,
        run_context=ctx,
        planner=planner,
        model_router=router,
        trace_collector=trace,
        tool_whitelist=whitelist,
        allow_sample_fallback=False,
    )
    result = await agent.research("分析贵州茅台未来投资价值")
    assert result.success, result.error
    state = result.state
    assert state.get("entity", {}).get("name") == "贵州茅台"
    assert state.get("plan")
    assert state.get("evidence_ledger")
    assert state.get("calculations")
    assert state.get("claims")
    assert state.get("final_answer")
    # calculations 必须绑定 source_evidence_ids
    for calc in state.get("calculations") or []:
        assert calc.get("source_evidence_ids"), calc

    # context 已写入 metadata
    meta = state.get("metadata") or {}
    assert meta.get("context_planner")
    assert meta.get("context_report")
    assert meta.get("context_quality_gate")

    metrics = evaluate_research_state(state)
    assert metrics["task_completion"] == 1.0
    assert metrics["evidence_coverage"] >= 0.9
    assert metrics["calculation_link_accuracy"] >= 0.9
    assert metrics["citation_completeness"] >= 0.9

    assert trace.current_trace is not None
    span_names = {s.name for s in trace.current_trace.spans}
    assert "resolve_intent_entity" in span_names
    assert "tool:company_resolver" in span_names
    assert "tool:financial_retrieval" in span_names
    assert "verify_report" in span_names


@pytest.mark.live
@pytest.mark.asyncio
async def test_memory_affects_second_query_metrics():
    ctx = RunContext(permissions=["*"])
    retriever = build_default_retriever()
    executor = ToolExecutor(build_tool_registry(retriever=retriever))
    router = FakeModelRouter()
    whitelist = set(DEFAULT_TOOL_WHITELIST)
    from financial_agent.memory.research_memory import ResearchMemoryStore

    memory = ResearchMemoryStore()
    planner = StructuredPlanner(model_router=router, tool_whitelist=whitelist)
    agent = FinancialResearchAgent(
        AgentMetadata(id="fra", name="FRA", version="0.1.0"),
        AgentConfig(),
        tool_executor=executor,
        run_context=ctx,
        planner=planner,
        model_router=router,
        memory=memory,
        tool_whitelist=whitelist,
    )
    r1 = await agent.research("分析贵州茅台成长性与估值")
    assert r1.success
    assert "关注成长性" in memory.preferences or "revenue_growth" in memory.preferred_metrics

    # 第二次：fallback 路径消费 memory（关闭 router 强制 template）
    planner2 = StructuredPlanner(model_router=None, tool_whitelist=whitelist)
    agent.planner = planner2
    agent._ready = False
    agent._graph = None
    r2 = await agent.research("继续分析贵州茅台")
    assert r2.success
    plan = r2.state.get("plan") or {}
    fin = next(t for t in plan.get("tasks") or [] if t.get("id") == "financial_metrics")
    assert "revenue_growth" in (fin.get("metrics") or []) or "cagr" in (
        fin.get("metrics") or []
    )
