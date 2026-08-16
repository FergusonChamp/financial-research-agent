"""Analysis Signal + Scenario 层单测。"""

from __future__ import annotations

import pytest

from financial_agent.evidence.claim_factory import format_signal_claim
from financial_agent.evidence.schemas import CalculationResult
from financial_agent.signals import build_analysis_signals, build_scenarios
from financial_agent.signals.growth import build_growth_signals
from financial_agent.signals.profitability import build_profitability_signals


def _calc(metric: str, value: float, period: str, cid: str | None = None) -> CalculationResult:
    return CalculationResult(
        id=cid or f"calc_{metric}_{period}",
        metric=metric,
        inputs={},
        formula=metric,
        value=value,
        unit="ratio" if "margin" in metric or metric in {"cagr", "roe", "revenue_growth"} else "x",
        period=period,
        source_evidence_ids=["ev1"],
    )


def test_growth_high_rate_and_quality_with_margin_pressure():
    calcs = [
        _calc("cagr", 0.20, "2021-2024"),
        _calc("gross_margin", 0.50, "2021"),
        _calc("gross_margin", 0.45, "2024"),
        _calc("earnings_growth", 0.08, "2024"),
    ]
    signals, lims = build_growth_signals(calculations=calcs)
    by_name = {s.name: s for s in signals}
    assert by_name["growth_rate"].label == "high"
    assert by_name["growth_quality"].label in {"medium", "low"}
    assert "margin_pressure" in by_name["growth_quality"].drivers or "margin_pressure" in (
        by_name["growth_quality"].risks
    )
    assert by_name["growth_rate"].calculation_ids


def test_profitability_margin_trend_improving():
    calcs = [
        _calc("gross_margin", 0.40, "2021"),
        _calc("gross_margin", 0.46, "2024"),
        _calc("roe", 0.22, "2024"),
    ]
    signals, _ = build_profitability_signals(calculations=calcs)
    by_name = {s.name: s for s in signals}
    assert by_name["margin_trend"].label == "improving"
    assert by_name["roe_level"].label == "high"


def test_missing_data_yields_limitations_not_fiction():
    signals, lims = build_analysis_signals(
        facts=[],
        calculations=[],
        evidence=[],
        focus_areas=["growth", "profitability"],
    )
    assert signals == []
    assert any(x.startswith("missing_signal:") for x in lims)


def test_format_signal_claim_lineage():
    calcs = [_calc("cagr", 0.18, "2022-2024", "calc_cagr1")]
    signals, _ = build_growth_signals(calculations=calcs)
    claim = format_signal_claim(signals[0])
    assert claim.claim_type == "analytical"
    assert "calc_cagr1" in claim.calculation_ids
    assert claim.metadata.get("signal_ids")
    assert claim.metadata.get("not_investment_advice") is True
    assert "买入" not in claim.text and "卖出" not in claim.text


def test_scenarios_margin_direction_biases_assumptions():
    improving = [
        {
            "id": "s1",
            "domain": "growth",
            "name": "growth_rate",
            "label": "high",
            "confidence": 0.8,
            "drivers": [],
            "risks": [],
            "inputs": {},
        },
        {
            "id": "s2",
            "domain": "profitability",
            "name": "margin_trend",
            "label": "improving",
            "confidence": 0.8,
            "drivers": ["margin_expansion"],
            "risks": [],
            "inputs": {},
        },
    ]
    deteriorating = [
        improving[0],
        {
            **improving[1],
            "id": "s3",
            "label": "deteriorating",
            "drivers": ["margin_pressure"],
            "risks": ["margin_compression"],
        },
    ]
    bull_set = build_scenarios(improving, focus_areas=["growth", "profitability"])
    bear_set = build_scenarios(deteriorating, focus_areas=["growth", "profitability"])
    assert {s.name for s in bull_set} == {"bull", "base", "bear"}
    bull = next(s for s in bull_set if s.name == "bull")
    bear = next(s for s in bear_set if s.name == "bear")
    assert any("利润率" in a or "扩张" in a for a in bull.assumptions)
    assert any("走弱" in a or "利润率" in a for a in bear.assumptions)
    forbidden = ("买入", "卖出", "看多", "看空", "目标价")
    for scn in bull_set + bear_set:
        blob = " ".join(scn.assumptions + scn.risks)
        assert not any(w in blob for w in forbidden)


def test_risk_only_focus_skips_financial_scenarios():
    signals, lims = build_analysis_signals(
        facts=[],
        calculations=[],
        evidence=[
            {
                "id": "e1",
                "content": "x" * 20,
                "metadata": {"topic": "risk"},
            }
        ],
        focus_areas=["risk"],
    )
    assert any(s.name == "risk_coverage" for s in signals)
    scn = build_scenarios(signals, focus_areas=["risk"])
    assert scn == []


@pytest.mark.asyncio
async def test_emit_analysis_signals_node_writes_state():
    from financial_agent.agent.nodes import FinancialNodeFactory
    from financial_agent.agent.state import FinancialAgentState
    from financial_agent.executor.engine import BoundedExecutionEngine
    from financial_agent.planner.planner import StructuredPlanner
    from agent_base.agent_core.context import RunContext
    from agent_base.tools.executor import ToolExecutor
    from agent_base.tools.registry import ToolRegistry
    from financial_agent.memory.research_memory import ResearchMemoryStore

    factory = FinancialNodeFactory(
        planner=StructuredPlanner(tool_whitelist={"financial_retrieval"}),
        engine=BoundedExecutionEngine(
            research=None,  # type: ignore[arg-type]
            financial=None,  # type: ignore[arg-type]
            valuation=None,  # type: ignore[arg-type]
            analysis=None,  # type: ignore[arg-type]
        ),
        memory=ResearchMemoryStore(),
        run_context=RunContext(
            tenant_id="t", user_id="u", session_id="s", permissions=["*"]
        ),
        tool_executor=ToolExecutor(ToolRegistry()),
    )
    state: FinancialAgentState = {
        "query": "成长性",
        "intent": {"focus_areas": ["growth", "profitability"]},
        "facts": [],
        "calculations": [
            _calc("cagr", 0.16, "2021-2024").model_dump(),
            _calc("gross_margin", 0.4, "2021").model_dump(),
            _calc("gross_margin", 0.42, "2024").model_dump(),
            _calc("roe", 0.19, "2024").model_dump(),
        ],
        "evidence_ledger": [],
        "claims": [],
        "warnings": [],
        "metadata": {},
        "node_domain_status": {},
    }
    out = await factory.emit_analysis_signals(state)
    assert out["analysis_signals"]
    assert out["scenarios"]
    assert any(c.get("claim_type") == "analytical" for c in out["claims"])
    assert out["node_domain_status"]["analysis_signals"] == "done"


def test_route_after_merge_goes_to_annotate_evidence():
    from financial_agent.agent.nodes import route_after_merge, route_after_select

    assert route_after_select({"current_task_id": None}) == "annotate_evidence"
    assert (
        route_after_merge({"plan": {"tasks": []}, "task_status": {}})
        == "annotate_evidence"
    )
