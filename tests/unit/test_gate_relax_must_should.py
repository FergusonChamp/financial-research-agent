"""放宽确定性门控：must/should、replan 保留 facts、直答不受 entity_error 硬失败。"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from agent_base.agent_core.context import RunContext

from financial_agent.agent.nodes import FinancialNodeFactory
from financial_agent.context.engine import create_default_context_engine
from financial_agent.evidence.schemas import TaskStatus
from financial_agent.llm.fake_router import FakeModelRouter
from financial_agent.planner.planner import StructuredPlanner
from financial_agent.research.procedure import (
    ResearchProcedure,
    ResearchStep,
    audit_procedure_completion,
    step_task_id,
)
from financial_agent.research.procedure.templates import PROCEDURE_TEMPLATES


def test_should_incomplete_is_soft_not_critical():
    must = ResearchStep(
        id="valuation",
        name="Valuation",
        objective="估值",
        capability_id="valuation_snapshot",
        research_methods=["valuation_snapshot"],
        required_capabilities=["valuation_snapshot"],
        requirement_ids=[],
        priority="must",
        status="pending",
    )
    should = ResearchStep(
        id="risk_analysis",
        name="Risk",
        objective="风险",
        capability_id="qualitative_topic_research",
        research_methods=["qualitative_research"],
        required_capabilities=["qualitative_topic_research"],
        requirement_ids=[],
        priority="should",
        status="pending",
    )
    proc = ResearchProcedure(
        question_type="company_investment_analysis",
        steps=[must, should],
        execution_order=["valuation", "risk_analysis"],
    )
    # 单 method 步骤使用 proc_{step_id}
    task_status = {
        step_task_id("valuation"): TaskStatus.SUCCEEDED.value,
        step_task_id("risk_analysis"): TaskStatus.PENDING.value,
    }
    cov = audit_procedure_completion(proc, task_status=task_status, facts=[])
    assert cov.critical_incomplete is False
    assert cov.soft_incomplete is True
    assert "risk_analysis" in cov.soft_incomplete_steps
    assert "valuation" not in cov.must_incomplete_steps


def test_must_incomplete_is_critical():
    must = ResearchStep(
        id="historical_growth",
        name="Growth",
        objective="增长",
        capability_id="financial_metric_retrieval",
        research_methods=["metric_collection"],
        required_capabilities=["financial_metric_retrieval"],
        priority="must",
    )
    proc = ResearchProcedure(
        question_type="growth_analysis",
        steps=[must],
        execution_order=["historical_growth"],
    )
    cov = audit_procedure_completion(
        proc,
        task_status={step_task_id("historical_growth"): TaskStatus.PENDING.value},
        facts=[],
    )
    assert cov.critical_incomplete is True
    assert "historical_growth" in cov.must_incomplete_steps


def test_investment_template_marks_must_should():
    steps = {s.id: s for s in PROCEDURE_TEMPLATES["company_investment_analysis"]}
    assert steps["historical_growth"].priority == "must"
    assert steps["profitability"].priority == "must"
    assert steps["valuation"].priority == "must"
    # 投资研究：商业/竞争/风险为 must；财务质量仍为 should
    assert steps["business_overview"].priority == "must"
    assert steps["competition_landscape"].priority == "must"
    assert steps["risk_analysis"].priority == "must"
    assert steps["financial_quality"].priority == "should"
    assert steps["financial_quality"].required is False
    assert steps["valuation"].is_must() is True


@pytest.mark.asyncio
async def test_gate_pass_when_llm_answered_despite_must_incomplete():
    router = FakeModelRouter(
        answerability_override={
            "answered": True,
            "unanswered_aspects": [],
            "suggested_retrieval_goals": [],
            "reason": "answered",
        }
    )
    factory = FinancialNodeFactory(
        planner=MagicMock(),
        engine=MagicMock(),
        memory=MagicMock(),
        run_context=RunContext(tenant_id="t", user_id="u", trace_id="tr"),
        tool_executor=MagicMock(),
        context_engine=create_default_context_engine(),
        model_router=router,
    )
    proc = ResearchProcedure(
        question_type="company_investment_analysis",
        steps=[
            ResearchStep(
                id="valuation",
                name="Valuation",
                objective="估值",
                capability_id="valuation_snapshot",
                research_methods=["valuation_snapshot"],
                required_capabilities=["valuation_snapshot"],
                priority="must",
            ),
            ResearchStep(
                id="risk_analysis",
                name="Risk",
                objective="风险",
                capability_id="qualitative_topic_research",
                research_methods=["qualitative_research"],
                required_capabilities=["qualitative_topic_research"],
                priority="should",
            ),
        ],
        execution_order=["valuation", "risk_analysis"],
    )
    facts = [{"ticker": "600519", "metric": "pe", "period": "2024", "value": 25}]
    state = {
        "query": "茅台还值得投吗？",
        "intent": {"focus_areas": ["valuation"]},
        "verification": {"passed": True, "issues": [], "warning_codes": []},
        "retry_count": 0,
        "replan_count": 0,
        "evidence_ledger": [{"id": "e1", "content": "估值摘要"}],
        "calculations": [{"id": "c1", "metric": "pe", "value": 25}],
        "facts": facts,
        "claims": [{"id": "n1", "claim_type": "numeric", "text": "PE=25"}],
        "research_procedure": proc.model_dump(),
        "task_status": {
            step_task_id("valuation"): TaskStatus.PENDING.value,
            step_task_id("risk_analysis"): TaskStatus.PENDING.value,
        },
        "report": {
            "title": "投资简报",
            "entity": "贵州茅台",
            "period": "2024",
            "executive_summary": "估值尚可",
            "sections": [{"title": "估值", "content": "PE 合理"}],
            "claims": [],
            "evidence_ids": ["e1"],
            "calculation_ids": ["c1"],
            "unanswered_aspects": [],
            "limitations": [],
            "status": "completed",
        },
        "warnings": [],
        "node_domain_status": {},
        "metadata": {},
        "requirement_schema": {
            "question_type": "x",
            "research_question": "q",
            "requirements": [],
        },
    }
    out = await factory.quality_gate(state)
    assert out["gate_action"] == "pass"
    assert out["run_status"] == "degraded"
    lims = (out.get("report") or {}).get("limitations") or []
    assert any("must" in str(x) for x in lims)
    assert any("should" in str(x) for x in lims)


@pytest.mark.asyncio
async def test_replan_keeps_facts_and_clears_report():
    router = FakeModelRouter(
        answerability_override={
            "answered": False,
            "unanswered_aspects": ["valuation"],
            "suggested_retrieval_goals": ["补充估值"],
            "reason": "gap",
        }
    )
    factory = FinancialNodeFactory(
        planner=MagicMock(),
        engine=MagicMock(),
        memory=MagicMock(),
        run_context=RunContext(tenant_id="t", user_id="u", trace_id="tr"),
        tool_executor=MagicMock(),
        context_engine=create_default_context_engine(),
        model_router=router,
    )
    facts = [{"ticker": "600519", "metric": "revenue", "period": "2024", "value": 1}]
    state = {
        "query": "茅台估值？",
        "intent": {"focus_areas": ["valuation"]},
        "verification": {"passed": True, "issues": [], "warning_codes": []},
        "retry_count": 0,
        "replan_count": 0,
        "evidence_ledger": [{"id": "e1", "content": "营收"}],
        "calculations": [{"id": "c1", "metric": "pe", "value": 30}],
        "facts": facts,
        "claims": [
            {"id": "n1", "claim_type": "numeric", "text": "x"},
            {"id": "q1", "claim_type": "qualitative", "text": "y"},
        ],
        "report": {
            "title": "t",
            "entity": "贵州茅台",
            "executive_summary": "s",
            "sections": [{"title": "a", "content": "b"}],
            "status": "ok",
        },
        "warnings": [],
        "node_domain_status": {},
        "metadata": {},
    }
    out = await factory.quality_gate(state)
    assert out["gate_action"] == "replan"
    assert "facts" not in out  # 不覆盖 → 保留原 facts
    assert out.get("report") is None
    assert out.get("verification") is None
    assert out.get("final_answer") is None
    # replan 保留 calculations（不再清空）
    assert "calculations" not in out or out.get("calculations")


@pytest.mark.asyncio
async def test_direct_answer_ignores_entity_error():
    planner = StructuredPlanner(model_router=None, tool_whitelist=set())
    tool_executor = MagicMock()
    tool_executor.execute = AsyncMock(
        return_value=MagicMock(success=False, output=None, error="entity_not_found")
    )
    factory = FinancialNodeFactory(
        planner=planner,
        engine=MagicMock(),
        memory=MagicMock(),
        run_context=RunContext(tenant_id="t", user_id="u", trace_id="tr"),
        tool_executor=tool_executor,
        context_engine=create_default_context_engine(),
        model_router=None,
    )
    out = await factory.resolve_intent_entity({"query": "什么是市盈率PE？", "context": {}})
    assert out.get("needs_research") is False
    assert out.get("entity_error") is None
    assert out.get("run_status") == "completed"
    assert out.get("final_answer")
    lims = (out.get("report") or {}).get("limitations") or []
    assert any("无公司主体" in str(x) for x in lims)

    finalized = await factory.finalize_direct_answer(out)
    assert finalized.get("run_status") == "completed"
    assert finalized.get("gate_action") == "pass"
