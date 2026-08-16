"""小型金融评测题。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from agent_base.agent_core.config import AgentConfig
from agent_base.agent_core.context import RunContext
from agent_base.agent_core.metadata import AgentMetadata
from agent_base.tools.executor import ToolExecutor

from financial_agent.agent.financial_agent import FinancialResearchAgent
from financial_agent.evaluation.metrics import evaluate_research_state
from financial_agent.executor.policy import DEFAULT_TOOL_WHITELIST
from financial_agent.llm.fake_router import FakeModelRouter
from financial_agent.planner.planner import StructuredPlanner
from financial_agent.retrieval.rag_integration import build_default_retriever
from financial_agent.tools import build_tool_registry

CASES_PATH = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "financial_agent"
    / "evaluation"
    / "cases.json"
)


@pytest.mark.live
@pytest.mark.asyncio
@pytest.mark.parametrize("case", json.loads(CASES_PATH.read_text(encoding="utf-8")))
async def test_evaluation_case(case: dict):
    ctx = RunContext(tenant_id="local", user_id="eval", permissions=["*"])
    whitelist = set(DEFAULT_TOOL_WHITELIST)
    router = FakeModelRouter()
    agent = FinancialResearchAgent(
        AgentMetadata(id="financial-research", name="FRA", version="0.1.0"),
        AgentConfig(),
        tool_executor=ToolExecutor(
            build_tool_registry(retriever=build_default_retriever())
        ),
        run_context=ctx,
        planner=StructuredPlanner(model_router=router, tool_whitelist=whitelist),
        model_router=router,
        tool_whitelist=whitelist,
        allow_sample_fallback=False,
    )
    result = await agent.research(case["query"])
    assert result.success, result.error
    state = result.state
    assert state.get("entity", {}).get("name") == case["expected_entity"]
    if case.get("expected_ticker"):
        assert state.get("entity", {}).get("ticker") == case["expected_ticker"]
    if case.get("min_evidence"):
        assert len(state.get("evidence_ledger") or []) >= case["min_evidence"]
    if case.get("min_calculations"):
        assert len(state.get("calculations") or []) >= case["min_calculations"]
    metrics = evaluate_research_state(state)
    if case.get("require_numeric_claims"):
        assert metrics["calculation_link_accuracy"] >= 0.9
    assert metrics["task_completion"] >= 0.66
