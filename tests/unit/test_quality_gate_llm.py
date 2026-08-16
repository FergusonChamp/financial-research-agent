"""Quality Gate LLM 可回答性裁判单测。"""

from __future__ import annotations

import pytest

from financial_agent.agent.nodes import FinancialNodeFactory
from financial_agent.context.engine import ContextSource, create_default_context_engine
from financial_agent.context.node_policies import QUALITY_GATE_CONTEXT_POLICY
from financial_agent.llm.fake_router import FakeModelRouter
from financial_agent.verification.answerability import assess_answerability_with_llm


def _gate_prompt(
    *,
    query: str,
    intent: dict,
    report: dict,
    evidence: list[dict] | None = None,
    calculations: list[dict] | None = None,
) -> str:
    state = {
        "query": query,
        "intent": intent,
        "report": report,
        "evidence_ledger": evidence or [],
        "calculations": calculations or [],
        "verification": {"passed": True, "issues": [], "warning_codes": []},
    }
    return create_default_context_engine().build(
        QUALITY_GATE_CONTEXT_POLICY,
        ContextSource(state=state),
    ).serialized


@pytest.mark.asyncio
async def test_assess_answerability_llm_gap():
    router = FakeModelRouter(
        answerability_override={
            "answered": False,
            "unanswered_aspects": ["competition"],
            "suggested_retrieval_goals": ["补充竞争格局与市占率材料"],
            "reason": "未正面回答竞争问题",
        }
    )
    query = "茅台竞争格局如何？"
    intent = {"focus_areas": ["competition"]}
    report = {
        "title": "财务摘要",
        "executive_summary": "营收增长稳定",
        "sections": [{"title": "财务", "content": "营收 100 亿"}],
    }
    evidence = [{"id": "e1", "document": "年报", "content": "营收"}]
    calculations = [{"id": "c1", "metric": "revenue_growth", "value": 0.1}]
    result = await assess_answerability_with_llm(
        model_router=router,
        query=query,
        intent=intent,
        report=report,
        evidence=evidence,
        calculations=calculations,
        context_prompt=_gate_prompt(
            query=query,
            intent=intent,
            report=report,
            evidence=evidence,
            calculations=calculations,
        ),
    )
    assert result.source == "llm"
    assert result.answered is False
    assert "competition" in result.unanswered_aspects
    assert result.suggested_retrieval_goals
    assert len(router.calls) == 1
    messages = router.calls[0]
    assert [message.role.value for message in messages] == ["system", "user"]
    assert "质量门控裁判" in str(messages[0].content)
    assert "[answer:candidate_answer]" in str(messages[1].content)
    assert "[system:" not in str(messages[1].content)


@pytest.mark.asyncio
async def test_assess_answerability_llm_pass():
    router = FakeModelRouter(
        answerability_override={
            "answered": True,
            "unanswered_aspects": [],
            "suggested_retrieval_goals": [],
            "reason": "已覆盖",
        }
    )
    query = "茅台营收增长如何？"
    intent = {"focus_areas": ["growth"]}
    report = {
        "title": "增长",
        "executive_summary": "营收同比增长 15%",
        "sections": [{"title": "增长", "content": "CAGR 与驱动因素清晰"}],
    }
    result = await assess_answerability_with_llm(
        model_router=router,
        query=query,
        intent=intent,
        report=report,
        context_prompt=_gate_prompt(query=query, intent=intent, report=report),
    )
    assert result.source == "llm"
    assert result.answered is True
    assert result.unanswered_aspects == []


@pytest.mark.asyncio
async def test_assess_answerability_llm_fallback_rules():
    router = FakeModelRouter(fail_answerability=True)
    query = "茅台竞争格局如何？"
    intent = {"focus_areas": ["competition"]}
    report = {
        "title": "财务",
        "executive_summary": "营收增长",
        "sections": [{"title": "财务", "content": "利润率稳定"}],
    }
    evidence = [{"id": "e1", "content": "营收利润"}]
    calculations = [{"id": "c1", "metric": "margin", "value": 0.5}]
    result = await assess_answerability_with_llm(
        model_router=router,
        query=query,
        intent=intent,
        report=report,
        evidence=evidence,
        calculations=calculations,
        context_prompt=_gate_prompt(
            query=query,
            intent=intent,
            report=report,
            evidence=evidence,
            calculations=calculations,
        ),
    )
    assert result.source == "llm_fallback_rules"
    assert result.answered is False
    assert "competition" in result.unanswered_aspects


@pytest.mark.asyncio
async def test_quality_gate_node_calls_llm_and_replans():
    from unittest.mock import MagicMock

    from agent_base.agent_core.context import RunContext

    router = FakeModelRouter(
        answerability_override={
            "answered": False,
            "unanswered_aspects": ["competition"],
            "suggested_retrieval_goals": ["补充竞争格局材料"],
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

    state = {
        "query": "茅台竞争格局如何？",
        "intent": {"focus_areas": ["competition"]},
        "verification": {"passed": True, "issues": [], "warning_codes": []},
        "retry_count": 0,
        "replan_count": 0,
        "evidence_ledger": [
            {"id": "e1", "document": "年报", "content": "营收与利润摘要"}
        ],
        "calculations": [{"id": "c1", "metric": "margin", "value": 0.5}],
        "report": {
            "title": "财务摘要",
            "entity": "贵州茅台",
            "period": "2024",
            "executive_summary": "财务稳健",
            "sections": [{"title": "财务", "content": "营收增长"}],
            "claims": [],
            "evidence_ids": ["e1"],
            "calculation_ids": ["c1"],
            "unanswered_aspects": [],
            "status": "ok",
        },
        "warnings": [],
        "node_domain_status": {},
        "metadata": {},
    }
    out = await factory.quality_gate(state)
    assert out["gate_action"] == "replan"
    assert "competition" in out["unanswered_aspects"]
    assert out["metadata"]["llm_called"] is True
    assert out["metadata"]["answerability_source"] == "llm"
    assert any("补充竞争" in w for w in out["warnings"])


def test_engine_quality_gate_policy():
    result = create_default_context_engine().build(
        QUALITY_GATE_CONTEXT_POLICY,
        ContextSource(
            state={
            "query": "估值贵不贵？",
            "intent": {"focus_areas": ["valuation"]},
            "report": {
                "title": "t",
                "executive_summary": "摘要",
                "sections": [{"title": "估值", "content": "PE 偏高"}],
            },
            "evidence_ledger": [{"id": "e1", "content": "估值讨论"}],
            "calculations": [{"id": "c1", "metric": "pe", "value": 30}],
            "verification": {"passed": True},
            }
        ),
    )
    ids = {item.id for item in result.items}
    assert "question" in ids
    assert "candidate_answer" in ids
    assert "verification" in ids
    assert "requirement_schema" in ids
    assert "facts_coverage" in ids
    assert not any(item.type == "system" for item in result.items)
