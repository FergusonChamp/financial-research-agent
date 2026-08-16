"""信号构建共用工具。"""

from __future__ import annotations

from typing import Any, Iterable
from uuid import uuid4

from financial_agent.evidence.schemas import AnalysisSignal, CalculationResult


def new_signal_id(prefix: str = "sig") -> str:
    return f"{prefix}_{uuid4().hex[:10]}"


def as_calcs(raw: Iterable[Any]) -> list[CalculationResult]:
    out: list[CalculationResult] = []
    for item in raw or []:
        if isinstance(item, CalculationResult):
            out.append(item)
        elif isinstance(item, dict):
            try:
                out.append(CalculationResult.model_validate(item))
            except Exception:  # noqa: BLE001
                continue
    return out


def calcs_for_metric(calcs: list[CalculationResult], *metrics: str) -> list[CalculationResult]:
    wanted = {m.lower() for m in metrics}
    return [c for c in calcs if str(c.metric or "").lower() in wanted]


def pick_latest(calcs: list[CalculationResult]) -> CalculationResult | None:
    if not calcs:
        return None
    return sorted(calcs, key=lambda c: str(c.period or ""), reverse=True)[0]


def as_ratio(value: float | None) -> float | None:
    """将百分数或小数统一为小数比率。"""
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if abs(v) > 1.5:
        return v / 100.0
    return v


def fact_series(
    facts: list[dict[str, Any]],
    metric: str,
) -> list[tuple[str, float, str]]:
    """返回 (period, value, fact_id) 按 period 排序。"""
    rows: list[tuple[str, float, str]] = []
    for raw in facts or []:
        if not isinstance(raw, dict):
            continue
        if str(raw.get("metric") or "").lower() != metric.lower():
            continue
        try:
            value = float(raw["value"])
        except (KeyError, TypeError, ValueError):
            continue
        rows.append(
            (
                str(raw.get("period") or ""),
                value,
                str(raw.get("fact_id") or raw.get("id") or ""),
            )
        )
    rows.sort(key=lambda x: x[0])
    return rows


def make_signal(
    *,
    domain: str,
    name: str,
    label: str,
    confidence: float,
    drivers: list[str] | None = None,
    risks: list[str] | None = None,
    inputs: dict[str, Any] | None = None,
    fact_ids: list[str] | None = None,
    calculation_ids: list[str] | None = None,
    evidence_ids: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> AnalysisSignal:
    return AnalysisSignal(
        id=new_signal_id(domain[:3] if domain else "sig"),
        domain=domain,
        name=name,
        label=label,
        confidence=max(0.0, min(1.0, float(confidence))),
        drivers=list(drivers or []),
        risks=list(risks or []),
        inputs=dict(inputs or {}),
        fact_ids=[x for x in (fact_ids or []) if x],
        calculation_ids=[x for x in (calculation_ids or []) if x],
        evidence_ids=[x for x in (evidence_ids or []) if x],
        method="rule_v1",
        metadata=dict(metadata or {}),
    )
