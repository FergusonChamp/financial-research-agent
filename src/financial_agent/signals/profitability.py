"""盈利能力域分析信号（确定性规则）。"""

from __future__ import annotations

from typing import Any

from financial_agent.evidence.schemas import AnalysisSignal, CalculationResult
from financial_agent.signals import thresholds as T
from financial_agent.signals._util import (
    as_ratio,
    calcs_for_metric,
    fact_series,
    make_signal,
    pick_latest,
)


def _margin_trend_from_values(values: list[float]) -> tuple[str, float | None]:
    if len(values) < 2:
        return "stable", None
    delta = values[-1] - values[0]
    if delta >= T.MARGIN_IMPROVE:
        return "improving", delta
    if delta <= T.MARGIN_DETERIORATE:
        return "deteriorating", delta
    return "stable", delta


def build_profitability_signals(
    *,
    calculations: list[CalculationResult],
    facts: list[dict[str, Any]] | None = None,
) -> tuple[list[AnalysisSignal], list[str]]:
    signals: list[AnalysisSignal] = []
    limitations: list[str] = []
    facts = list(facts or [])

    margin_calcs = calcs_for_metric(
        calculations, "gross_margin", "net_margin", "margin"
    )
    values: list[float] = []
    calc_ids: list[str] = []
    fact_ids: list[str] = []
    if margin_calcs:
        ordered = sorted(margin_calcs, key=lambda c: str(c.period or ""))
        for c in ordered:
            r = as_ratio(c.value)
            if r is None:
                continue
            values.append(r)
            calc_ids.append(c.id)
    else:
        for metric in ("gross_margin", "net_margin"):
            series = fact_series(facts, metric)
            if len(series) >= 2:
                for period, value, fid in series:
                    r = as_ratio(value)
                    if r is None:
                        continue
                    values.append(r)
                    if fid:
                        fact_ids.append(fid)
                break

    if len(values) >= 2:
        trend, delta = _margin_trend_from_values(values)
        risks = ["margin_compression"] if trend == "deteriorating" else []
        drivers = {
            "improving": ["margin_expansion"],
            "deteriorating": ["margin_pressure"],
            "stable": ["stable_margins"],
        }[trend]
        signals.append(
            make_signal(
                domain="profitability",
                name="margin_trend",
                label=trend,
                confidence=0.8,
                drivers=drivers,
                risks=risks,
                inputs={
                    "first_margin": values[0],
                    "last_margin": values[-1],
                    "margin_delta": delta,
                },
                calculation_ids=calc_ids,
                fact_ids=fact_ids,
            )
        )
    else:
        limitations.append("missing_signal:margin_trend")

    roe_calc = pick_latest(calcs_for_metric(calculations, "roe"))
    roe_val: float | None = None
    roe_calc_ids: list[str] = []
    roe_fact_ids: list[str] = []
    if roe_calc is not None:
        roe_val = as_ratio(roe_calc.value)
        roe_calc_ids = [roe_calc.id]
    else:
        series = fact_series(facts, "roe")
        if series:
            roe_val = as_ratio(series[-1][1])
            if series[-1][2]:
                roe_fact_ids.append(series[-1][2])

    if roe_val is not None:
        if roe_val >= T.ROE_HIGH:
            label = "high"
        elif roe_val >= T.ROE_MEDIUM:
            label = "medium"
        else:
            label = "low"
        signals.append(
            make_signal(
                domain="profitability",
                name="roe_level",
                label=label,
                confidence=0.8,
                drivers=["high_roe"] if label == "high" else [],
                risks=["low_roe"] if label == "low" else [],
                inputs={"roe": roe_val},
                calculation_ids=roe_calc_ids,
                fact_ids=roe_fact_ids,
            )
        )
    else:
        limitations.append("missing_signal:roe_level")

    return signals, limitations
