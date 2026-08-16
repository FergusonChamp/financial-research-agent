"""LLM-first Intent Solution 与 Gate replan_advice。"""

from __future__ import annotations

import pytest
from agent_base.agent_core.context import RunContext
from agent_base.tools.executor import ToolExecutor

from financial_agent.agent.graph import build_financial_graph
from financial_agent.agent.nodes import (
    FinancialNodeFactory,
    route_after_gate,
    route_after_resolve,
)
from financial_agent.context.engine import ContextBuilderEngine, ContextSource
from financial_agent.context.node_policies import (
    INTENT_PLANNER_CONTEXT_POLICY,
    QUALITY_GATE_CONTEXT_POLICY,
)
from financial_agent.context.providers.default import provide_planning_history
from financial_agent.context.contracts import ContextSpec
from financial_agent.evidence.schemas import DateRange, EntityRef
from financial_agent.executor.policy import DEFAULT_TOOL_WHITELIST
from financial_agent.llm.fake_router import FakeModelRouter
from financial_agent.memory.research_memory import ResearchMemoryStore
from financial_agent.planner.intent_solution import (
    normalize_intent_solution,
    rule_intent_solution,
)
from financial_agent.planner.planner import StructuredPlanner
from financial_agent.tools import build_tool_registry
from financial_agent.verification.answerability import assess_answerability_with_llm


_TOOLS = set(DEFAULT_TOOL_WHITELIST)


def test_rule_intent_solution_direct_for_concept():
    sol = rule_intent_solution("什么是市盈率PE？")
    assert sol["needs_research"] is False
    assert sol["direct_answer"]


def test_normalize_maps_investment_question_type():
    sol = normalize_intent_solution(
        {
            "needs_research": True,
            "question_type": "investment_analysis",
            "focus_areas": ["valuation", "growth"],
            "goal": "分析投资价值",
        },
        query="分析贵州茅台投资价值",
    )
    assert sol["question_type"] == "company_investment_analysis"
    assert "valuation" in sol["focus_areas"]


def test_compile_solution_to_plan_uses_focus():
    planner = StructuredPlanner(tool_whitelist=_TOOLS)
    sol = normalize_intent_solution(
        {
            "needs_research": True,
            "question_type": "company_investment_analysis",
            "focus_areas": ["growth", "profitability", "valuation"],
            "goal": "投资价值",
        },
        query="分析贵州茅台投资价值",
    )
    plan = planner.compile_solution_to_plan(
        query="分析贵州茅台投资价值",
        entity=EntityRef(name="贵州茅台", ticker="600519"),
        period=DateRange(start="2022", end="2024", label="2022-2024"),
        intent_solution=sol,
    )
    assert len(plan.tasks) >= 2
    assert plan.research_procedure


def test_planning_history_includes_replan_advice():
    items = provide_planning_history(
        ContextSource(
            state={
                "replan_count": 1,
                "unanswered_aspects": ["valuation"],
                "replan_advice": {
                    "reason": "未覆盖估值",
                    "unanswered_aspects": ["valuation"],
                    "suggested_retrieval_goals": ["补充 PE/PB 与同业比较"],
                },
            }
        ),
        ContextSpec("planning_history", "planning_history", "history", 95),
    )
    assert items
    assert "补充 PE/PB" in items[0].content
    assert "未覆盖估值" in items[0].content


def test_route_after_resolve_and_gate():
    assert (
        route_after_resolve({"needs_research": False, "entity_error": None})
        == "finalize_direct_answer"
    )
    assert (
        route_after_resolve({"needs_research": True, "entity_error": None})
        == "select_ready_tasks"
    )
    assert route_after_gate({"gate_action": "replan"}) == "resolve_intent_entity"
    assert route_after_gate({"gate_action": "retry"}) == "select_ready_tasks"


def test_graph_has_no_create_plan_node():
    ctx = RunContext(tenant_id="t", user_id="u", permissions=["*"])
    graph = build_financial_graph(
        tool_executor=ToolExecutor(build_tool_registry()),
        run_context=ctx,
        planner=StructuredPlanner(tool_whitelist=_TOOLS),
        memory=ResearchMemoryStore(),
        tool_whitelist=_TOOLS,
    )
    nodes = set(graph.get_graph().nodes)
    assert "create_plan" not in nodes
    assert "finalize_direct_answer" in nodes


@pytest.mark.asyncio
async def test_fake_intent_and_gate_prompts():
    router = FakeModelRouter()
    from agent_base.llm.types import ChatMessage, Role

    intent_msgs = [
        ChatMessage(
            role=Role.SYSTEM,
            content="你是金融研究意图与方案规划 Agent。needs_research research_outline",
        ),
        ChatMessage(role=Role.USER, content="分析贵州茅台投资价值"),
    ]
    r1 = await router.achat("chat.default", intent_msgs)
    data = __import__("json").loads(r1.message.content)
    assert data["needs_research"] is True

    gate_msgs = [
        ChatMessage(role=Role.SYSTEM, content="你是金融研究报告质量门控裁判。"),
        ChatMessage(
            role=Role.USER,
            content="[input:question]\n茅台怎么样\n\n[answer:candidate_answer]\n{}",
        ),
    ]
    r2 = await router.achat("chat.default", gate_msgs)
    g = __import__("json").loads(r2.message.content)
    assert g["answered"] is True


@pytest.mark.asyncio
async def test_quality_gate_context_contains_question_and_report():
    engine = ContextBuilderEngine()
    result = engine.build(
        QUALITY_GATE_CONTEXT_POLICY,
        ContextSource(
            state={
                "query": "贵州茅台是否值得投资？",
                "report": {
                    "title": "茅台报告",
                    "executive_summary": "结论摘要",
                    "sections": [{"title": "回答", "content": "部分回答"}],
                    "limitations": [],
                },
                "verification": {"passed": True, "issues": []},
                "requirement_schema": {"question_type": "x", "requirements": []},
                "capability_plan": {"assignments": [], "blocked_requirements": []},
                "research_procedure": {"steps": [], "execution_order": []},
                "metadata": {
                    "evidence_completeness": {
                        "coverage": {"complete": False},
                        "missing_fields": [{"metric": "pe"}],
                    }
                },
                "facts": [],
            }
        ),
    )
    assert "贵州茅台是否值得投资" in result.serialized
    assert "茅台报告" in result.serialized or "结论摘要" in result.serialized
    assert "facts_coverage" in result.serialized or "missing_fields" in result.serialized


@pytest.mark.asyncio
async def test_assess_answerability_llm_not_forced_by_coverage():
    router = FakeModelRouter(
        answerability_override={
            "answered": True,
            "unanswered_aspects": [],
            "suggested_retrieval_goals": [],
            "reason": "已覆盖",
        }
    )
    result = await assess_answerability_with_llm(
        model_router=router,
        query="分析估值",
        report={"title": "t", "executive_summary": "已回答估值", "sections": []},
        coverage={
            "coverage": {"complete": False},
            "missing_fields": [{"metric": "pe"}],
        },
        context_prompt="[input:question]\n分析估值\n\n[answer:candidate_answer]\n已回答",
    )
    assert result.answered is True
    assert result.source == "llm"


@pytest.mark.asyncio
async def test_intent_planner_policy_builds():
    engine = ContextBuilderEngine()
    result = engine.build(
        INTENT_PLANNER_CONTEXT_POLICY,
        ContextSource(
            state={
                "query": "分析宁德时代增长",
                "entity": {"name": "宁德时代", "ticker": "300750"},
                "analysis_period": {"start": "2022", "end": "2024", "label": "2022-2024"},
                "replan_count": 1,
                "unanswered_aspects": ["growth"],
                "replan_advice": {
                    "reason": "增长未答",
                    "suggested_retrieval_goals": ["补充营收增速"],
                    "unanswered_aspects": ["growth"],
                },
            },
            capabilities=[{"name": "financial_retrieval", "description": "retr"}],
        ),
    )
    assert "宁德时代" in result.serialized
    assert "补充营收增速" in result.serialized
