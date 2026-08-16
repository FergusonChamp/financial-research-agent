"""估值域分析信号：相对档位，非买卖建议。"""

from __future__ import annotations

from typing import Any

from financial_agent.evidence.schemas import AnalysisSignal, CalculationResult
from financial_agent.signals import thresholds as T
from financial_agent.signals._util import (
    calcs_for_metric,
    fact_series,
    make_signal,
    pick_latest,
)


def _pe_band(pe: float) -> str:
    if pe < T.PE_CHEAP:
        return "cheap"
    if pe > T.PE_RICH:
        return "rich"
    return "fair"


def _pb_band(pb: float) -> str:
    if pb < T.PB_CHEAP:
        return "cheap"
    if pb > T.PB_RICH:
        return "rich"
    return "fair"


def build_valuation_signals(
    *,
    calculations: list[CalculationResult],
    facts: list[dict[str, Any]] | None = None,
) -> tuple[list[AnalysisSignal], list[str]]:
    signals: list[AnalysisSignal] = []
    limitations: list[str] = []
    facts = list(facts or [])

    pe_calc = pick_latest(calcs_for_metric(calculations, "pe"))
    pb_calc = pick_latest(calcs_for_metric(calculations, "pb"))
    pe: float | None = None
    pb: float | None = None
    calc_ids: list[str] = []
    fact_ids: list[str] = []
    evidence_ids: list[str] = []

    if pe_calc is not None:
        pe = float(pe_calc.value)
        calc_ids.append(pe_calc.id)
        evidence_ids.extend(pe_calc.source_evidence_ids or [])
    else:
        series = fact_series(facts, "pe")
        if series:
            pe = float(series[-1][1])
            if series[-1][2]:
                fact_ids.append(series[-1][2])

    if pb_calc is not None:
        pb = float(pb_calc.value)
        calc_ids.append(pb_calc.id)
        evidence_ids.extend(pb_calc.source_evidence_ids or [])
    else:
        series = fact_series(facts, "pb")
        if series:
            pb = float(series[-1][1])
            if series[-1][2]:
                fact_ids.append(series[-1][2])

    if pe is None and pb is None:
        limitations.append("missing_signal:valuation_level")
        return signals, limitations

    # 以 PE 为主、PB 为辅合成档位
    if pe is not None:
        label = _pe_band(pe)
    else:
        label = _pb_band(float(pb))  # type: ignore[arg-type]

    risks: list[str] = []
    drivers: list[str] = []
    if label == "rich":
        risks.append("valuation_elevated")
        drivers.append("high_multiple")
    elif label == "cheap":
        drivers.append("low_multiple")
    else:
        drivers.append("mid_multiple")

    signals.append(
        make_signal(
            domain="valuation",
            name="valuation_level",
            label=label,
            confidence=0.75 if pe is not None else 0.6,
            drivers=drivers,
            risks=risks,
            inputs={"pe": pe, "pb": pb},
            calculation_ids=list(dict.fromkeys(calc_ids)),
            fact_ids=list(dict.fromkeys(fact_ids)),
            evidence_ids=list(dict.fromkeys(evidence_ids)),
            metadata={"band_basis": "absolute_rule_v1", "not_investment_advice": True},
        )
    )
    return signals, limitations
