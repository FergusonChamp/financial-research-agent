"""Reporter 的 Policy/Prompt 消费合约。"""

from __future__ import annotations

import pytest

from financial_agent.agent.llm_report import generate_llm_report
from financial_agent.context.engine import ContextSource, create_default_context_engine
from financial_agent.context.node_policies import REPORT_CONTEXT_POLICY
from financial_agent.evidence.schemas import (
    CalculationResult,
    Claim,
    Evidence,
    ResearchPlan,
)
from financial_agent.llm.fake_router import FakeModelRouter


@pytest.mark.asyncio
async def test_reporter_consumes_policy_context_as_only_user_message():
    plan = ResearchPlan(
        entity="贵州茅台",
        ticker="600519",
        period="2022-2024",
        tasks=[],
    )
    evidence = [
        Evidence(
            id="e1",
            source="annual_report",
            document="2024 年报",
            content="公司披露收入保持增长。",
        )
    ]
    calculations = [
        CalculationResult(
            id="c1",
            metric="revenue_growth",
            inputs={"current": 115, "previous": 100},
            formula="current / previous - 1",
            value=0.15,
            unit="%",
            source_evidence_ids=["e1"],
        )
    ]
    claims = [
        Claim(
            id="cl1",
            text="收入保持增长",
            evidence_ids=["e1"],
            calculation_ids=["c1"],
        )
    ]
    state = {
        "query": "贵州茅台营收增长如何？",
        "intent": {"focus_areas": ["growth"]},
        "plan": plan.model_dump(),
        "evidence_ledger": [item.model_dump() for item in evidence],
        "calculations": [item.model_dump() for item in calculations],
        "claims": [item.model_dump() for item in claims],
        "task_status": {},
        "warnings": [],
    }
    context = create_default_context_engine().build(
        REPORT_CONTEXT_POLICY,
        ContextSource(state=state),
    )
    router = FakeModelRouter()

    report = await generate_llm_report(
        model_router=router,
        model_alias="chat.default",
        plan=plan,
        claims=claims,
        evidence=evidence,
        calculations=calculations,
        context_prompt=context.serialized,
        user_query=state["query"],
        intent=state["intent"],
    )

    assert report.title
    messages = router.calls[0]
    assert [message.role.value for message in messages] == ["system", "user"]
    assert "资深金融分析师" in str(messages[0].content)
    user_prompt = str(messages[1].content)
    assert "[input:question]" in user_prompt
    assert "[plan:plan_summary]" in user_prompt
    assert "[evidence:facts]" in user_prompt or "[requirement:research_framework]" in user_prompt
    assert "[calculation:calculations]" in user_prompt
    assert "[system:" not in user_prompt
