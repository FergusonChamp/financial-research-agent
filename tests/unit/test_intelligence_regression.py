"""Intelligence 层回归：replan 清空、claim 剥离、id lineage、grounding 保 id。"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from agent_base.agent_core.context import RunContext

from financial_agent.agent.nodes import FinancialNodeFactory
from financial_agent.agent.report_grounding import ground_report_body
from financial_agent.context.engine import create_default_context_engine
from financial_agent.evidence.schemas import (
    CalculationResult,
    Claim,
    Evidence,
    ReportSection,
    ResearchReport,
)
from financial_agent.llm.fake_router import FakeModelRouter
from financial_agent.signals import build_analysis_signals, build_research_drivers
from financial_agent.thesis import compose_research_thesis


def _calc(metric: str, value: float, period: str) -> CalculationResult:
    return CalculationResult(
        id=f"calc_{metric}_{period}",
        metric=metric,
        inputs={},
        formula=metric,
        value=value,
        unit="ratio",
        period=period,
        source_evidence_ids=["ev1"],
    )


@pytest.mark.asyncio
async def test_quality_gate_replan_clears_intelligence_layer():
    router = FakeModelRouter(
        answerability_override={
            "answered": False,
            "unanswered_aspects": ["competition"],
            "suggested_retrieval_goals": ["补充竞争格局"],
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
    facts = [{"id": "f1", "ticker": "600519", "metric": "revenue", "period": "2024", "value": 100}]
    evidence = [{"id": "e1", "document": "年报", "content": "营收与利润摘要"}]
    calcs = [{"id": "c1", "metric": "margin", "value": 0.5}]
    state = {
        "query": "茅台竞争格局如何？",
        "intent": {"focus_areas": ["competition"]},
        "verification": {"passed": True, "issues": [], "warning_codes": []},
        "retry_count": 0,
        "replan_count": 0,
        "evidence_ledger": evidence,
        "calculations": calcs,
        "facts": facts,
        "analysis_signals": [{"id": "sig1", "domain": "growth", "name": "growth_rate", "label": "g"}],
        "scenarios": [{"id": "scn1", "name": "base"}],
        "signal_limitations": ["missing_signal:x"],
        "evidence_annotations": [{"evidence_id": "e1", "research_topic": "risk"}],
        "research_drivers": [{"id": "d1", "driver": "x", "mechanism": "m", "impact": "i"}],
        "research_thesis": {
            "statement": "s",
            "validation_questions": ["需要补充渠道库存证据"],
        },
        "counter_check": {"suggested_retrieval_goals": ["补充风险披露"]},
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
    assert out["analysis_signals"] == []
    assert out["scenarios"] == []
    assert out["signal_limitations"] == []
    assert out["evidence_annotations"] == []
    assert out["research_drivers"] == []
    assert out["research_thesis"] is None
    assert out["counter_check"] is None
    assert "facts" not in out
    assert "evidence_ledger" not in out
    assert "calculations" not in out or out.get("calculations")
    goals = (out.get("replan_advice") or {}).get("suggested_retrieval_goals") or []
    assert any("渠道库存" in g or "风险披露" in g or "竞争" in g for g in goals)


@pytest.mark.asyncio
async def test_emit_analysis_signals_strips_stale_analytical_claims():
    factory = FinancialNodeFactory(
        planner=MagicMock(),
        engine=MagicMock(),
        memory=MagicMock(),
        run_context=RunContext(tenant_id="t", user_id="u", trace_id="tr"),
        tool_executor=MagicMock(),
        context_engine=create_default_context_engine(),
    )
    state = {
        "intent": {"focus_areas": ["growth", "profitability"]},
        "facts": [],
        "calculations": [
            _calc("cagr", 0.16, "2021-2024").model_dump(),
            _calc("gross_margin", 0.4, "2021").model_dump(),
            _calc("gross_margin", 0.42, "2024").model_dump(),
        ],
        "evidence_ledger": [],
        "evidence_annotations": [],
        "claims": [
            {
                "id": "stale_a",
                "text": "旧分析结论",
                "claim_type": "analytical",
                "metadata": {"source": "analysis_signal"},
            },
            {
                "id": "keep_n",
                "text": "数值 claim",
                "claim_type": "numeric",
                "calculation_ids": ["calc_cagr_2021-2024"],
            },
        ],
        "warnings": [],
        "metadata": {},
        "node_domain_status": {},
    }
    out = await factory.emit_analysis_signals(state)
    claim_ids = {c["id"] for c in out["claims"]}
    assert "stale_a" not in claim_ids
    assert "keep_n" in claim_ids
    assert out["analysis_signals"]
    assert any(c.get("claim_type") == "analytical" for c in out["claims"])


def test_signal_driver_thesis_id_lineage():
    signals, lims = build_analysis_signals(
        facts=[],
        calculations=[
            _calc("cagr", 0.16, "2021-2024"),
            _calc("gross_margin", 0.45, "2021"),
            _calc("gross_margin", 0.38, "2024"),
            _calc("roe", 0.18, "2024"),
        ],
        evidence=[],
        focus_areas=["growth", "profitability"],
    )
    assert signals
    sig_ids = {s.id for s in signals}
    drivers = build_research_drivers(signals=signals, signal_limitations=lims)
    assert drivers
    for d in drivers:
        if d.signal_id:
            assert d.signal_id in sig_ids
    thesis, _ = compose_research_thesis(
        signals=signals,
        research_drivers=drivers,
        focus_areas=["growth", "profitability"],
        signal_limitations=lims,
    )
    assert thesis is not None
    for sid in thesis.supporting_signal_ids:
        assert sid in sig_ids
    driver_ids = set((thesis.metadata or {}).get("driver_ids") or [])
    assert driver_ids
    assert driver_ids <= {d.id for d in drivers}


def test_grounding_preserves_fact_and_calc_ids():
    calc_id = "calc_growth_2023"
    fact = {
        "id": "fact_rev_2023",
        "ticker": "600519",
        "metric": "revenue",
        "period": "2023",
        "value": 120.0,
        "unit": "亿元",
    }
    claim = Claim(
        id="c1",
        text="营收增长20%",
        claim_type="numeric",
        calculation_ids=[calc_id],
        evidence_ids=["e1"],
        metadata={"fact_ids": [fact["id"]]},
    )
    report = ResearchReport(
        title="t",
        entity="贵州茅台",
        executive_summary="贵州茅台2023年营收120.0亿元，同比增长20%。",
        sections=[ReportSection(title="s", content="净利润60.0亿元。", claims=["c1"])],
        claims=[claim],
        status="complete",
    )
    evidence = [
        Evidence(
            id="e1",
            source="akshare://x",
            document="d",
            period="2023",
            content="x",
            metadata={"revenue": 120.0, "net_profit": 60.0, "ticker": "600519"},
        )
    ]
    calcs = [
        CalculationResult(
            id=calc_id,
            metric="revenue_growth",
            inputs={"current": 120.0, "previous": 100.0},
            formula="x",
            value=0.2,
            unit="ratio",
            period="2022-2023",
            source_evidence_ids=["e1"],
        )
    ]
    grounded, new_claims = ground_report_body(
        report,
        claims=[claim],
        calculations=calcs,
        evidence=evidence,
        facts=[fact],
    )
    all_claims = list(grounded.claims or []) + list(new_claims or [])
    by_id = {c.id: c for c in all_claims}
    assert "c1" in by_id
    assert calc_id in (by_id["c1"].calculation_ids or [])
    assert "e1" in (by_id["c1"].evidence_ids or [])
    assert (by_id["c1"].metadata or {}).get("fact_ids") == [fact["id"]]
    assert "[未绑定数字已删除]" not in grounded.executive_summary
    assert "c1" in (grounded.sections[0].claims or [])
