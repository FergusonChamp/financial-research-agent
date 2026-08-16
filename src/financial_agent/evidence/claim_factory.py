"""数值 Claim 工厂：由 Fact/Calculation/Signal 格式化生成，避免文本与链接漂移。"""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from financial_agent.evidence.fact_table import FactRecord
from financial_agent.evidence.schemas import AnalysisSignal, CalculationResult, Claim


def format_calculation_claim(
    calc: CalculationResult,
    *,
    entity: str | None = None,
) -> Claim:
    label = entity or str((calc.metadata or {}).get("company") or "")
    metric = calc.metric
    period = calc.period or ""
    if calc.unit in {"ratio", "%"} or metric in {
        "revenue_growth",
        "cagr",
        "margin",
        "net_margin",
        "gross_margin",
        "roe",
        "roa",
        "debt_ratio",
    }:
        text = f"{label} 的 {metric} 为 {float(calc.value) * 100:.2f}%（期间 {period}）"
    elif calc.unit in {"x"} or metric in {"pe", "pb"}:
        text = f"{label} 的 {metric} 为 {float(calc.value):.2f}x（期间 {period}）"
    else:
        unit = calc.unit or ""
        text = f"{label} 的 {metric} 为 {float(calc.value):.2f}{unit}（期间 {period}）"
    return Claim(
        id=f"claim_{uuid4().hex[:10]}",
        text=text,
        evidence_ids=list(calc.source_evidence_ids or []),
        calculation_ids=[calc.id],
        confidence=0.9,
        claim_type="numeric",
        metadata={
            "ticker": str((calc.metadata or {}).get("ticker") or ""),
            "company": label,
            "metric": metric,
            "period": period,
            "source": "calculation",
        },
    )


def format_fact_claim(fact: FactRecord) -> Claim:
    label = fact.company or fact.ticker
    if fact.unit in {"%", "ratio"} or fact.metric in {
        "gross_margin",
        "roe",
        "roa",
        "net_margin",
    }:
        value = float(fact.value)
        text = (
            f"{label} 的 {fact.metric} 为 {value * 100:.2f}%（期间 {fact.period}）"
            if value <= 1.5
            else f"{label} 的 {fact.metric} 为 {value:.2f}%（期间 {fact.period}）"
        )
    else:
        text = (
            f"{label} 的 {fact.metric} 为 {float(fact.value):.2f}"
            f"{fact.unit}（期间 {fact.period}）"
        )
    return Claim(
        id=f"claim_{uuid4().hex[:10]}",
        text=text,
        evidence_ids=[fact.source_evidence_id] if fact.source_evidence_id else [],
        calculation_ids=[fact.calculation_id] if fact.calculation_id else [],
        confidence=0.85,
        claim_type="numeric",
        metadata={
            "ticker": fact.ticker,
            "company": fact.company,
            "metric": fact.metric,
            "period": fact.period,
            "fact_id": fact.fact_id,
            "source": "fact",
        },
    )


_LABEL_ZH = {
    "high": "高",
    "medium": "中等",
    "low": "低",
    "improving": "改善",
    "deteriorating": "走弱",
    "stable": "平稳",
    "cheap": "偏低",
    "fair": "中性",
    "rich": "偏高",
    "covered": "已覆盖",
    "insufficient": "不足",
    "elevated": "偏高",
    "moderate": "适中",
}

_NAME_ZH = {
    "growth_rate": "收入增长水平",
    "growth_quality": "增长质量",
    "growth_drivers": "增长驱动",
    "margin_trend": "利润率趋势",
    "roe_level": "ROE 水平",
    "valuation_level": "估值相对档位",
    "risk_coverage": "风险信息覆盖",
    "leverage_pressure": "杠杆压力",
}


def _fmt_pct(value: Any) -> str | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if abs(v) <= 1.5:
        v *= 100.0
    return f"{v:.2f}%"


def format_signal_claim(signal: AnalysisSignal | dict[str, Any]) -> Claim:
    """将分析信号转为 analytical claim（模板句，非买卖建议）。"""
    sig = (
        signal
        if isinstance(signal, AnalysisSignal)
        else AnalysisSignal.model_validate(signal)
    )
    name_zh = _NAME_ZH.get(sig.name, sig.name)
    label_zh = _LABEL_ZH.get(sig.label, sig.label)
    parts = [f"{name_zh}为{label_zh}"]
    inputs = dict(sig.inputs or {})
    for key in (
        "growth_rate",
        "revenue_growth_rate",
        "profit_growth_rate",
        "margin_delta",
        "roe",
        "debt_ratio",
    ):
        if key in inputs and inputs[key] is not None:
            pct = _fmt_pct(inputs[key])
            if pct:
                parts.append(f"{key}={pct}")
    for key in ("pe", "pb"):
        if inputs.get(key) is not None:
            try:
                parts.append(f"{key}={float(inputs[key]):.2f}x")
            except (TypeError, ValueError):
                pass
    if sig.drivers:
        parts.append("驱动：" + "、".join(sig.drivers[:4]))
    if sig.risks:
        parts.append("关注：" + "、".join(sig.risks[:4]))
    text = "；".join(parts) + "。"
    return Claim(
        id=f"claim_{uuid4().hex[:10]}",
        text=text,
        evidence_ids=list(sig.evidence_ids or []),
        calculation_ids=list(sig.calculation_ids or []),
        confidence=float(sig.confidence or 0.6),
        claim_type="analytical",
        metadata={
            "source": "analysis_signal",
            "signal_ids": [sig.id],
            "signal_domain": sig.domain,
            "signal_name": sig.name,
            "signal_label": sig.label,
            "fact_ids": list(sig.fact_ids or []),
            "not_investment_advice": True,
        },
    )
