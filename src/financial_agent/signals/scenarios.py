"""情景引擎：由分析信号生成牛/基/熊条件情景（非点预测）。"""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from financial_agent.evidence.schemas import AnalysisSignal, ResearchScenario

# research_drivers 可为 ResearchDriver 或 dict


def _signal_map(signals: list[AnalysisSignal]) -> dict[str, AnalysisSignal]:
    return {s.name: s for s in signals}


def _cagr_band(growth_label: str | None) -> str:
    if growth_label == "high":
        return "10-15%"
    if growth_label == "medium":
        return "5-10%"
    if growth_label == "low":
        return "0-5%"
    return "uncertain"


def build_scenarios(
    signals: list[AnalysisSignal] | list[dict[str, Any]],
    *,
    focus_areas: list[str] | None = None,
    horizon: str = "3y",
    annotations: list[dict[str, Any]] | None = None,
    thesis_risks: list[str] | None = None,
    research_drivers: list[dict[str, Any]] | list[Any] | None = None,
) -> list[ResearchScenario]:
    """按信号规则树生成 bull/base/bear；优先吸收 ResearchDriver.driver。"""
    parsed: list[AnalysisSignal] = []
    for s in signals or []:
        if isinstance(s, AnalysisSignal):
            parsed.append(s)
        elif isinstance(s, dict):
            try:
                parsed.append(AnalysisSignal.model_validate(s))
            except Exception:  # noqa: BLE001
                continue
    if not parsed:
        return []

    focus = {str(f).strip().lower() for f in (focus_areas or []) if str(f).strip()}
    # 纯风险问句不造财务情景树
    if focus and focus <= {"risk", "competition", "business_quality"}:
        return []

    by_name = _signal_map(parsed)
    growth = by_name.get("growth_rate")
    quality = by_name.get("growth_quality")
    margin = by_name.get("margin_trend")
    valuation = by_name.get("valuation_level")
    risk_cov = by_name.get("risk_coverage")

    support_ids = [s.id for s in parsed]
    growth_label = growth.label if growth else None
    band = _cagr_band(growth_label)

    ann_ev_ids = [
        str(a.get("evidence_id"))
        for a in (annotations or [])
        if isinstance(a, dict) and a.get("evidence_id")
    ]
    ann_supports = []
    for a in annotations or []:
        if isinstance(a, dict):
            ann_supports.extend(str(x) for x in (a.get("supports") or []) if x)

    bull_assumptions = [
        "行业需求与公司份额至少维持当前趋势",
        "经营效率不显著恶化",
    ]
    bear_assumptions = [
        "竞争或需求走弱压制收入弹性",
        "利润率承压使增长质量下降",
    ]
    base_assumptions = [
        "收入与利润大致延续近期可观测趋势",
        "估值与风险环境无剧烈结构性变化",
    ]

    bull_drivers = ["demand_resilient", "execution_stable"]
    base_drivers = ["trend_continuation"]
    bear_drivers = ["demand_softness"]

    bull_risks: list[str] = []
    bear_risks: list[str] = ["demand_softness", "margin_pressure"]
    if margin and margin.label == "improving":
        bull_assumptions.append("利润率扩张延续，放大盈利弹性")
        bull_drivers.append("margin_expansion")
    if margin and margin.label == "deteriorating":
        bear_assumptions.append("利润率继续走弱")
        bear_risks.append("margin_compression")
        bear_drivers.append("competition_or_cost_pressure")
    if quality and quality.label == "high":
        bull_assumptions.append("收入与利润增长匹配，增长质量较好")
        bull_drivers.append("high_growth_quality")
    if quality and quality.label in {"medium", "low"} and "margin_pressure" in (
        quality.drivers + quality.risks
    ):
        bear_assumptions.append("规模扩张快于利润扩张")
        bear_drivers.append("volume_over_profit")
    if valuation and valuation.label == "rich":
        bull_risks.append("valuation_elevated")
        bear_risks.append("multiple_compression")
        bear_drivers.append("multiple_compression")
    if risk_cov and risk_cov.label == "insufficient":
        base_assumptions.append("风险信息披露仍不充分，情景不确定性偏高")
        bear_risks.append("risk_disclosure_thin")
        base_drivers.append("information_gap")
    for tag in ann_supports[:4]:
        if "competition" in tag or "pressure" in tag:
            bear_drivers.append(tag)
        elif "business" in tag or "expansion" in tag:
            bull_drivers.append(tag)
        else:
            base_drivers.append(tag)
    rd_ev: list[str] = []
    for raw in research_drivers or []:
        if hasattr(raw, "model_dump"):
            d = raw.model_dump()
        elif isinstance(raw, dict):
            d = raw
        else:
            continue
        name = str(d.get("driver") or "")
        if not name:
            continue
        rd_ev.extend(str(x) for x in (d.get("evidence_ids") or []) if x)
        if name in {
            "pricing_pressure",
            "cost_increase",
            "volume_over_profit",
            "information_gap",
            "multiple_compression_risk",
            "competitive_pressure",
        }:
            bear_drivers.append(name)
        elif name in {"margin_expansion", "demand_resilient", "revenue_expansion"}:
            bull_drivers.append(name)
        else:
            base_drivers.append(name)
    if rd_ev:
        ann_ev_ids = list(dict.fromkeys(ann_ev_ids + rd_ev))
    for r in thesis_risks or []:
        bear_risks.append(str(r))

    bull_band = band
    if growth_label == "high" and (not margin or margin.label != "deteriorating"):
        bull_band = "12-18%"
    bear_band = "0-5%" if growth_label != "low" else "-5-0%"
    base_band = band

    # 保证 drivers 非空
    bull_drivers = list(dict.fromkeys(bull_drivers)) or ["upside_optionality"]
    base_drivers = list(dict.fromkeys(base_drivers)) or ["base_trend"]
    bear_drivers = list(dict.fromkeys(bear_drivers)) or ["downside_pressure"]

    return [
        ResearchScenario(
            id=f"scn_bull_{uuid4().hex[:8]}",
            name="bull",
            horizon=horizon,
            assumptions=bull_assumptions,
            implied_metrics={"revenue_cagr_band": bull_band},
            supporting_signal_ids=support_ids,
            drivers=bull_drivers,
            evidence_ids=ann_ev_ids[:6],
            risks=bull_risks,
            metadata={"method": "rule_v1", "not_investment_advice": True},
        ),
        ResearchScenario(
            id=f"scn_base_{uuid4().hex[:8]}",
            name="base",
            horizon=horizon,
            assumptions=base_assumptions,
            implied_metrics={"revenue_cagr_band": base_band},
            supporting_signal_ids=support_ids,
            drivers=base_drivers,
            evidence_ids=ann_ev_ids[:6],
            risks=["trend_break"],
            metadata={"method": "rule_v1", "not_investment_advice": True},
        ),
        ResearchScenario(
            id=f"scn_bear_{uuid4().hex[:8]}",
            name="bear",
            horizon=horizon,
            assumptions=bear_assumptions,
            implied_metrics={"revenue_cagr_band": bear_band},
            supporting_signal_ids=support_ids,
            drivers=bear_drivers,
            evidence_ids=ann_ev_ids[:6],
            risks=list(dict.fromkeys(bear_risks)),
            metadata={"method": "rule_v1", "not_investment_advice": True},
        ),
    ]
