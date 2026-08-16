"""Gate LLM 403/传输失败时的软通过与 403 不重试。"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from agent_base.agent_core.context import RunContext
from agent_base.llm.types import ChatMessage, Role

from financial_agent.agent.nodes import FinancialNodeFactory
from financial_agent.context.engine import create_default_context_engine
from financial_agent.llm.traced_router import TracedModelRouter
from financial_agent.verification.answerability import (
    _coverage_aspects,
    assess_answerability,
    assess_answerability_with_llm,
)


def test_coverage_skips_bare_missing_source():
    aspects = _coverage_aspects(
        {
            "complete": False,
            "missing_fields": [
                {"code": "missing_source", "ticker": "600519"},
                {"code": "missing_metric", "metric": "pe", "ticker": "600519"},
            ],
        }
    )
    assert "general" not in aspects
    assert "valuation" in aspects


def test_rules_no_longer_fail_on_bare_missing_source_alone():
    result = assess_answerability(
        query="分析茅台投资价值",
        intent={"focus_areas": ["valuation"]},
        report={
            "executive_summary": "估值与盈利分析",
            "sections": [{"title": "估值", "content": "PE 约 20，PB 约 8"}],
        },
        evidence=[
            {
                "content": "市场快照含估值",
                "metadata": {"price": 1350.0, "pe": 20.0, "pb": 8.0},
            }
        ],
        calculations=[{"metric": "pe", "value": 20.0}],
        coverage={
            "complete": False,
            "missing_fields": [{"code": "missing_source", "ticker": "600519"}],
        },
    )
    assert result.answered is True


@pytest.mark.asyncio
async def test_answerability_soft_pass_on_403():
    router = MagicMock()
    router.achat = AsyncMock(
        side_effect=RuntimeError(
            "Client error '403 Forbidden' for url "
            "'https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions'"
        )
    )
    result = await assess_answerability_with_llm(
        model_router=router,
        query="分析贵州茅台投资价值",
        intent={"focus_areas": ["valuation"]},
        report={
            "executive_summary": "贵州茅台估值与增长摘要",
            "sections": [{"title": "Valuation", "content": "粗算PE约20"}],
            "status": "complete",
        },
        evidence=[{"id": "e1", "content": "股价", "metadata": {"price": 1350, "pe": 20}}],
        calculations=[{"metric": "pe", "value": 20}],
        coverage={"complete": True, "missing_fields": []},
        context_prompt="q\nr",
    )
    assert result.source == "llm_unavailable_soft"
    assert result.answered is True


@pytest.mark.asyncio
async def test_answerability_hard_rules_when_no_substance_on_403():
    router = MagicMock()
    router.achat = AsyncMock(side_effect=RuntimeError("403 Forbidden"))
    result = await assess_answerability_with_llm(
        model_router=router,
        query="分析贵州茅台投资价值",
        intent={"focus_areas": ["valuation"]},
        report={"executive_summary": "", "sections": []},
        evidence=[],
        calculations=[],
        coverage={"complete": False, "missing_fields": []},
        context_prompt="q",
    )
    assert result.source == "llm_fallback_rules"
    assert result.answered is False


@pytest.mark.asyncio
async def test_traced_router_fail_fast_on_403():
    inner = MagicMock()
    inner.achat = AsyncMock(side_effect=RuntimeError("403 Forbidden from upstream"))
    router = TracedModelRouter(inner, trace=None)
    with pytest.raises(RuntimeError, match="403"):
        await router.achat(
            "chat.default",
            [ChatMessage(role=Role.USER, content="hi")],
        )
    assert inner.achat.await_count == 1


@pytest.mark.asyncio
async def test_traced_router_retries_429():
    inner = MagicMock()
    inner.achat = AsyncMock(
        side_effect=[
            RuntimeError("429 rate limit"),
            RuntimeError("429 rate limit"),
            RuntimeError("429 rate limit"),
        ]
    )
    router = TracedModelRouter(inner, trace=None)
    with pytest.raises(RuntimeError, match="429"):
        await router.achat(
            "chat.default",
            [ChatMessage(role=Role.USER, content="hi")],
        )
    assert inner.achat.await_count == 3


@pytest.mark.asyncio
async def test_gate_completed_when_llm_403_but_substance_present():
    router = MagicMock()
    router.achat = AsyncMock(side_effect=RuntimeError("403 Forbidden"))
    factory = FinancialNodeFactory(
        planner=MagicMock(),
        engine=MagicMock(),
        memory=MagicMock(),
        run_context=RunContext(tenant_id="t", user_id="u", trace_id="tr"),
        tool_executor=MagicMock(),
        context_engine=create_default_context_engine(),
        model_router=router,
    )
    state = {
        "query": "分析贵州茅台未来三年投资价值",
        "intent": {"focus_areas": ["valuation", "growth", "profitability"]},
        "verification": {"passed": True, "issues": [], "warning_codes": []},
        "retry_count": 0,
        "replan_count": 0,
        "evidence_ledger": [
            {
                "id": "e1",
                "content": "市场快照 PE",
                "metadata": {"price": 1350.0, "pe": 20.0, "pb": 8.0},
            }
        ],
        "calculations": [
            {"id": "c1", "metric": "pe", "value": 20.0},
            {"id": "c2", "metric": "revenue_growth", "value": 0.15},
        ],
        "facts": [{"ticker": "600519", "metric": "pe", "period": "2024", "value": 20}],
        "claims": [{"id": "n1", "claim_type": "numeric", "text": "PE=20"}],
        "report": {
            "title": "投资简报",
            "entity": "贵州茅台",
            "period": "2024",
            "executive_summary": "估值与增长均可关注，毛利率保持高位。",
            "sections": [
                {"title": "Valuation", "content": "粗算PE约20，PB约8"},
                {"title": "Growth", "content": "营收增长约15%"},
            ],
            "claims": [],
            "evidence_ids": ["e1"],
            "calculation_ids": ["c1", "c2"],
            "unanswered_aspects": [],
            "limitations": [],
            "status": "completed",
        },
        "warnings": [],
        "node_domain_status": {},
        "metadata": {},
        "requirement_schema": {
            "question_type": "company_investment_analysis",
            "research_question": "q",
            "requirements": [],
        },
    }
    out = await factory.quality_gate(state)
    assert out["gate_action"] == "pass"
    assert out["run_status"] == "completed"
    assert (out.get("metadata") or {}).get("answerability_source") == "llm_unavailable_soft"


@pytest.mark.asyncio
async def test_gate_completed_on_soft_pass_despite_must_fact_gaps():
    """任务已成功但 requirement 事实细缺口仍标 critical 时，软通过应 completed。"""
    from financial_agent.evidence.schemas import TaskStatus
    from financial_agent.research.procedure import ResearchProcedure, ResearchStep

    router = MagicMock()
    router.achat = AsyncMock(side_effect=RuntimeError("403 Forbidden"))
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
                requirement_ids=["req_pe"],
                priority="must",
            )
        ],
        execution_order=["valuation"],
    )
    state = {
        "query": "分析茅台投资价值",
        "intent": {"focus_areas": ["valuation"]},
        "verification": {"passed": True, "issues": [], "warning_codes": []},
        "retry_count": 0,
        "replan_count": 0,
        "evidence_ledger": [
            {"id": "e1", "content": "估值", "metadata": {"price": 1, "pe": 20}}
        ],
        "calculations": [{"id": "c1", "metric": "pe", "value": 20}],
        "facts": [],  # 故意无 pe fact → critical_incomplete
        "claims": [],
        "research_procedure": proc.model_dump(),
        "task_status": {"proc_valuation": TaskStatus.SUCCEEDED.value},
        "requirement_schema": {
            "question_type": "company_investment_analysis",
            "research_question": "q",
            "requirements": [
                {
                    "id": "req_pe",
                    "entity": "600519",
                    "metric": "pe",
                    "periods": ["2024"],
                    "required": True,
                }
            ],
        },
        "report": {
            "title": "t",
            "entity": "贵州茅台",
            "executive_summary": "估值摘要足够长用于软通过判断",
            "sections": [{"title": "Valuation", "content": "PE 约 20"}],
            "status": "completed",
            "unanswered_aspects": [],
            "limitations": [],
        },
        "warnings": [],
        "node_domain_status": {},
        "metadata": {},
    }
    out = await factory.quality_gate(state)
    assert out["gate_action"] == "pass"
    # must 事实细缺口 → degraded（不降 Gate；should/must 完成度进 limitations）
    assert out["run_status"] == "degraded"
    lims = (out.get("report") or {}).get("limitations") or []
    assert any("must" in str(x) for x in lims)
