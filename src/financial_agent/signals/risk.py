"""风险域分析信号：覆盖度与杠杆压力（非买卖结论）。"""

from __future__ import annotations

from typing import Any

from financial_agent.evidence.schemas import AnalysisSignal, CalculationResult
from financial_agent.research.procedure.topic_coverage import evidence_covers_topics
from financial_agent.signals import thresholds as T
from financial_agent.signals._util import (
    as_ratio,
    calcs_for_metric,
    fact_series,
    make_signal,
    pick_latest,
)


def build_risk_signals(
    *,
    calculations: list[CalculationResult],
    facts: list[dict[str, Any]] | None = None,
    evidence: list[dict[str, Any]] | None = None,
) -> tuple[list[AnalysisSignal], list[str]]:
    signals: list[AnalysisSignal] = []
    limitations: list[str] = []
    facts = list(facts or [])
    evidence = list(evidence or [])

    # 优先看研究标注（annotate 写入的 research_topic/relevance）
    ann_covered = False
    for e in evidence:
        if not isinstance(e, dict):
            continue
        meta = e.get("metadata") or {}
        topic = str(meta.get("research_topic") or meta.get("topic") or "").lower()
        rel = str(meta.get("relevance") or "").lower()
        if topic in {"risk", "policy"} and rel in {"high", "medium"}:
            ann_covered = True
            break
    covered = ann_covered or evidence_covers_topics(evidence, ["risk", "policy"])
    ev_ids = [
        str(e.get("id") or "")
        for e in evidence
        if isinstance(e, dict) and e.get("id")
    ][:12]
    if covered:
        signals.append(
            make_signal(
                domain="risk",
                name="risk_coverage",
                label="covered",
                confidence=0.7,
                drivers=["qualitative_risk_evidence"],
                risks=[],
                inputs={"topics": ["risk", "policy"]},
                evidence_ids=ev_ids,
            )
        )
    else:
        limitations.append("missing_signal:risk_coverage")
        signals.append(
            make_signal(
                domain="risk",
                name="risk_coverage",
                label="insufficient",
                confidence=0.55,
                drivers=[],
                risks=["risk_disclosure_thin"],
                inputs={
                    "topics": ["risk", "policy"],
                    "min_chars": T.RISK_EVIDENCE_MIN_CHARS,
                },
                evidence_ids=ev_ids,
            )
        )

    debt_calc = pick_latest(
        calcs_for_metric(calculations, "debt_ratio", "leverage", "asset_liability_ratio")
    )
    leverage: float | None = None
    calc_ids: list[str] = []
    fact_ids: list[str] = []
    if debt_calc is not None:
        leverage = as_ratio(debt_calc.value)
        calc_ids = [debt_calc.id]
    else:
        for metric in ("debt_ratio", "asset_liability_ratio"):
            series = fact_series(facts, metric)
            if series:
                leverage = as_ratio(series[-1][1])
                if series[-1][2]:
                    fact_ids.append(series[-1][2])
                break

    if leverage is not None:
        if leverage >= T.LEVERAGE_HIGH:
            label = "high"
        elif leverage >= T.LEVERAGE_ELEVATED:
            label = "elevated"
        else:
            label = "moderate"
        signals.append(
            make_signal(
                domain="risk",
                name="leverage_pressure",
                label=label,
                confidence=0.75,
                drivers=[],
                risks=["leverage_pressure"] if label in {"high", "elevated"} else [],
                inputs={"debt_ratio": leverage},
                calculation_ids=calc_ids,
                fact_ids=fact_ids,
            )
        )
    # 无杠杆数据不强制 limitation（很多公司研究可不依赖）

    return signals, limitations
