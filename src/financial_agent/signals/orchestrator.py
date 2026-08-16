"""按 focus 编排分析信号与情景。"""

from __future__ import annotations

from typing import Any

from financial_agent.evidence.schemas import AnalysisSignal, CalculationResult, ResearchScenario
from financial_agent.signals._util import as_calcs
from financial_agent.signals.growth import build_growth_signals
from financial_agent.signals.profitability import build_profitability_signals
from financial_agent.signals.risk import build_risk_signals
from financial_agent.signals.scenarios import build_scenarios
from financial_agent.signals.valuation import build_valuation_signals

_FOCUS_DOMAINS: dict[str, tuple[str, ...]] = {
    "growth": ("growth",),
    "profitability": ("profitability",),
    "valuation": ("valuation", "growth"),
    "financials": ("growth", "profitability"),
    "risk": ("risk",),
    "peer_comparison": ("profitability", "growth"),
    "competition": ("risk",),
    "business_quality": ("growth", "profitability"),
}


def _domains_for_focus(focus_areas: list[str] | None, *, has_calcs: bool) -> list[str]:
    focus = [str(f).strip().lower() for f in (focus_areas or []) if str(f).strip()]
    domains: list[str] = []
    for f in focus:
        for d in _FOCUS_DOMAINS.get(f, ()):
            if d not in domains:
                domains.append(d)
    if not domains:
        # 无焦点：有计算则给财务域；否则仅尝试 risk（若有证据）
        if has_calcs:
            domains = ["growth", "profitability", "valuation"]
        else:
            domains = ["risk"]
    return domains


def build_analysis_signals(
    *,
    facts: list[dict[str, Any]] | None = None,
    calculations: list[Any] | None = None,
    evidence: list[dict[str, Any]] | None = None,
    focus_areas: list[str] | None = None,
) -> tuple[list[AnalysisSignal], list[str]]:
    """确定性构建分析信号；缺数据跳过并记 limitations。"""
    calcs = as_calcs(calculations or [])
    facts = list(facts or [])
    evidence = list(evidence or [])
    domains = _domains_for_focus(focus_areas, has_calcs=bool(calcs))

    signals: list[AnalysisSignal] = []
    limitations: list[str] = []

    if "growth" in domains:
        s, lim = build_growth_signals(calculations=calcs, facts=facts)
        signals.extend(s)
        limitations.extend(lim)
    if "profitability" in domains:
        s, lim = build_profitability_signals(calculations=calcs, facts=facts)
        signals.extend(s)
        limitations.extend(lim)
    if "valuation" in domains:
        s, lim = build_valuation_signals(calculations=calcs, facts=facts)
        signals.extend(s)
        limitations.extend(lim)
    if "risk" in domains:
        s, lim = build_risk_signals(
            calculations=calcs, facts=facts, evidence=evidence
        )
        signals.extend(s)
        limitations.extend(lim)

    return signals, list(dict.fromkeys(limitations))


def emit_signals_and_scenarios(
    *,
    facts: list[dict[str, Any]] | None = None,
    calculations: list[Any] | None = None,
    evidence: list[dict[str, Any]] | None = None,
    focus_areas: list[str] | None = None,
    annotations: list[dict[str, Any]] | None = None,
    thesis_risks: list[str] | None = None,
) -> tuple[list[AnalysisSignal], list[ResearchScenario], list[str]]:
    signals, limitations = build_analysis_signals(
        facts=facts,
        calculations=calculations,
        evidence=evidence,
        focus_areas=focus_areas,
    )
    scenarios = build_scenarios(
        signals,
        focus_areas=focus_areas,
        annotations=annotations,
        thesis_risks=thesis_risks,
    )
    return signals, scenarios, limitations
