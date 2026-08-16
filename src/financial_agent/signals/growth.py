"""增长域分析信号（确定性规则）。"""

from __future__ import annotations

from typing import Any

from financial_agent.evidence.schemas import AnalysisSignal, CalculationResult
from financial_agent.signals import thresholds as T
from financial_agent.signals._util import (
    as_ratio,
    calcs_for_metric,
    make_signal,
    pick_latest,
)


def _rate_label(rate: float) -> str:
    if rate >= T.GROWTH_HIGH:
        return "high"
    if rate >= T.GROWTH_MEDIUM:
        return "medium"
    return "low"


def build_growth_signals(
    *,
    calculations: list[CalculationResult],
    facts: list[dict[str, Any]] | None = None,
) -> tuple[list[AnalysisSignal], list[str]]:
    del facts  # 优先用 calc；缺 calc 时记 limitation
    signals: list[AnalysisSignal] = []
    limitations: list[str] = []

    rev_growth = pick_latest(calcs_for_metric(calculations, "revenue_growth", "cagr"))
    profit_growth = pick_latest(
        calcs_for_metric(calculations, "earnings_growth", "profit_growth", "net_profit_growth")
    )
    # CAGR 优先作为多期增长；否则用最近同比
    cagr = pick_latest(calcs_for_metric(calculations, "cagr"))
    growth_calc = cagr or rev_growth
    if growth_calc is None:
        limitations.append("missing_signal:growth_rate")
        return signals, limitations

    rate = as_ratio(growth_calc.value)
    if rate is None:
        limitations.append("missing_signal:growth_rate")
        return signals, limitations

    label = _rate_label(rate)
    signals.append(
        make_signal(
            domain="growth",
            name="growth_rate",
            label=label,
            confidence=0.85,
            drivers=["revenue_expansion"] if label != "low" else ["slowing_growth"],
            risks=["slowing_growth"] if label == "low" else [],
            inputs={
                "growth_metric": growth_calc.metric,
                "growth_rate": rate,
                "period": growth_calc.period,
            },
            calculation_ids=[growth_calc.id],
            evidence_ids=list(growth_calc.source_evidence_ids or []),
        )
    )

    # 增长质量：收入 vs 利润 / 利润率方向
    margin_calcs = calcs_for_metric(
        calculations, "gross_margin", "net_margin", "margin"
    )
    margin_delta: float | None = None
    margin_ids: list[str] = []
    if len(margin_calcs) >= 2:
        ordered = sorted(margin_calcs, key=lambda c: str(c.period or ""))
        a = as_ratio(ordered[0].value)
        b = as_ratio(ordered[-1].value)
        if a is not None and b is not None:
            margin_delta = b - a
            margin_ids = [ordered[0].id, ordered[-1].id]
    elif len(margin_calcs) == 1:
        margin_ids = [margin_calcs[0].id]

    profit_rate = as_ratio(profit_growth.value) if profit_growth else None
    drivers: list[str] = []
    risks: list[str] = []
    quality = "medium"
    if profit_rate is not None and rate is not None:
        if profit_rate >= rate - 0.02 and (margin_delta is None or margin_delta >= T.MARGIN_DETERIORATE):
            quality = "high"
            drivers.append("profit_keeps_pace")
        elif profit_rate < rate - 0.05 or (margin_delta is not None and margin_delta < T.MARGIN_DETERIORATE):
            quality = "medium" if label != "low" else "low"
            drivers.append("volume_expansion")
            drivers.append("margin_pressure")
            risks.append("slowing_growth_quality")
        else:
            quality = "medium"
            drivers.append("mixed_growth_mix")
    elif margin_delta is not None:
        if margin_delta >= T.MARGIN_IMPROVE:
            quality = "high"
            drivers.append("margin_expansion")
        elif margin_delta <= T.MARGIN_DETERIORATE:
            quality = "medium"
            drivers.append("volume_expansion")
            drivers.append("margin_pressure")
            risks.append("margin_compression")
        else:
            drivers.append("stable_margins")
    else:
        limitations.append("missing_signal:growth_quality_inputs")
        # 仍给弱质量信号
        quality = "medium" if label != "low" else "low"
        drivers.append("insufficient_profit_series")

    calc_ids = [growth_calc.id]
    if profit_growth:
        calc_ids.append(profit_growth.id)
    calc_ids.extend(margin_ids)

    signals.append(
        make_signal(
            domain="growth",
            name="growth_quality",
            label=quality,
            confidence=0.7 if profit_rate is not None or margin_delta is not None else 0.45,
            drivers=list(dict.fromkeys(drivers)),
            risks=list(dict.fromkeys(risks)),
            inputs={
                "revenue_growth_rate": rate,
                "profit_growth_rate": profit_rate,
                "margin_delta": margin_delta,
            },
            calculation_ids=list(dict.fromkeys(calc_ids)),
            evidence_ids=list(growth_calc.source_evidence_ids or []),
        )
    )

    # 驱动汇总信号
    driver_labels = []
    for s in signals:
        driver_labels.extend(s.drivers)
    if driver_labels:
        signals.append(
            make_signal(
                domain="growth",
                name="growth_drivers",
                label=driver_labels[0],
                confidence=0.65,
                drivers=list(dict.fromkeys(driver_labels))[:6],
                risks=[],
                inputs={"source_signals": [s.name for s in signals]},
                calculation_ids=list(dict.fromkeys(calc_ids)),
            )
        )
    return signals, limitations
