"""按研究需求审计证据完整性；本模块不执行 IO，也不修改输入。"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Literal

from pydantic import BaseModel, Field

from financial_agent.evidence.facts import FACT_TO_META
from financial_agent.evidence.schemas import ResearchRequirement
from financial_agent.executor.capabilities import normalize_metric

MissingCode = Literal[
    "missing_source",
    "missing_metric",
    "missing_period",
    "missing_peer",
    "insufficient_history",
]


class MissingField(BaseModel):
    code: MissingCode
    entity: str = ""
    ticker: str | None = None
    metric: str | None = None
    period: str | None = None
    source: str | None = None
    detail: str = ""


class CoverageSummary(BaseModel):
    total_cells: int = 0
    covered_cells: int = 0
    ratio: float = 1.0
    complete: bool = True
    missing_by_reason: dict[str, int] = Field(default_factory=dict)


class EvidenceCompletenessResult(BaseModel):
    coverage: CoverageSummary
    missing_fields: list[MissingField] = Field(default_factory=list)


_RAW_DEPENDENCIES: dict[str, tuple[str, ...]] = {
    "revenue_growth": ("revenue",),
    "earnings_growth": ("net_profit",),
    "cagr": ("revenue",),
    "margin": ("net_profit", "revenue"),
    "net_margin": ("net_profit", "revenue"),
    "gross_margin": ("gross_profit", "revenue"),
    "roe": ("net_profit", "equity"),
    "roa": ("net_profit", "total_assets"),
    "debt_ratio": ("total_liabilities", "total_assets"),
    "ocf": ("operating_cash_flow",),
    "fcf": ("operating_cash_flow", "investing_cash_flow"),
    "pe": ("price", "eps"),
    "pb": ("price", "book_value_per_share"),
}
_HISTORY_METRICS = {"revenue_growth", "cagr", "earnings_growth"}
_SNAPSHOT_METRICS = frozenset({"pe", "pb"})


def _as_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    if hasattr(value, "model_dump"):
        return value.model_dump()
    return {}


def _years(value: Any) -> list[str]:
    return re.findall(r"20\d{2}", str(value or ""))


def _entity_key(item: dict[str, Any]) -> tuple[str, str]:
    return str(item.get("name") or item.get("company") or ""), str(
        item.get("ticker") or ""
    )


def _matches_entity(
    record: dict[str, Any],
    entity: dict[str, Any],
    *,
    single_entity: bool,
) -> bool:
    if single_entity:
        return True
    name, ticker = _entity_key(entity)
    meta = _as_dict(record.get("metadata"))
    blob = " ".join(
        str(value or "")
        for value in (
            record.get("company"),
            record.get("ticker"),
            record.get("document"),
            record.get("content"),
            meta.get("company"),
            meta.get("ticker"),
        )
    )
    return bool((name and name in blob) or (ticker and ticker in blob))


def _record_source(record: dict[str, Any]) -> str:
    meta = _as_dict(record.get("metadata"))
    return " ".join(
        str(value or "").lower()
        for value in (
            record.get("source"),
            record.get("document"),
            meta.get("source_type"),
            meta.get("document_type"),
        )
    )


def _source_matches(required: str, blob: str) -> bool:
    aliases = {
        "annual_report": ("annual_report", "annual report", "年报", "财报"),
        "research": ("research", "研报", "研究"),
        "news": ("news", "新闻", "资讯"),
        "announcement": ("announcement", "公告"),
    }
    return any(alias in blob for alias in aliases.get(required, (required,)))


def _facts_by_period(records: list[dict[str, Any]]) -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    for record in records:
        meta = _as_dict(record.get("metadata"))
        default_periods = _years(record.get("period") or meta.get("period"))
        if record.get("metric"):
            metric = normalize_metric(str(record["metric"]))
            if metric:
                for period in default_periods or [""]:
                    found.setdefault(period, set()).add(metric)
        for key, value in meta.items():
            if value is None or key == "facts":
                continue
            metric = normalize_metric(str(key))
            canonical = metric or FACT_TO_META.get(str(key), str(key))
            for period in default_periods or [""]:
                found.setdefault(period, set()).add(canonical)
        for fact in meta.get("facts") or []:
            if not isinstance(fact, dict) or fact.get("value") is None:
                continue
            periods = _years(fact.get("period")) or default_periods or [""]
            field = str(fact.get("field") or "")
            metric = normalize_metric(field) or FACT_TO_META.get(field, field)
            for period in periods:
                found.setdefault(period, set()).add(metric)
    return found


def _metric_covered(
    metric: str,
    period: str,
    facts: dict[str, set[str]],
) -> bool:
    available = facts.get(period, set()) | facts.get("", set())
    if metric in available:
        return True
    dependencies = _RAW_DEPENDENCIES.get(metric)
    return bool(dependencies and set(dependencies).issubset(available))


def audit_requirement_schema(
    schema: Any,
    evidence: list[dict[str, Any] | Any] | None = None,
    calculations: list[dict[str, Any] | Any] | None = None,
    facts: list[dict[str, Any] | Any] | None = None,
) -> EvidenceCompletenessResult:
    """按字段级 RequirementSchema 审计；缺 ROE 等返回 missing_fields。"""
    from financial_agent.research.requirements import (
        RequirementSchema,
        requirements_to_summary,
    )

    parsed = (
        schema
        if isinstance(schema, RequirementSchema)
        else RequirementSchema.model_validate(schema or {})
    )
    # 先走摘要审计，再按 requirement items 补 topic 缺口
    summary = requirements_to_summary(parsed)
    # 仅 required=true 的指标进入摘要；附加 facts 行参与覆盖
    fact_rows = [_as_dict(item) for item in facts or []]
    enriched_calcs = [*[ _as_dict(c) for c in calculations or [] ], *fact_rows]
    # facts 伪装成带 metadata 的 evidence 行以便 _facts_by_period 识别
    fact_as_evidence = []
    for fact in fact_rows:
        if fact.get("value") is None and fact.get("metric") is None:
            continue
        fact_as_evidence.append(
            {
                "period": fact.get("period"),
                "metric": fact.get("metric") or fact.get("field"),
                "metadata": {
                    "ticker": fact.get("ticker"),
                    "company": fact.get("company"),
                    "subject_ticker": fact.get("ticker"),
                    str(fact.get("metric") or fact.get("field") or ""): fact.get("value"),
                    "facts": [
                        {
                            "field": fact.get("metric") or fact.get("field"),
                            "value": fact.get("value"),
                            "period": fact.get("period"),
                        }
                    ],
                },
                "content": "",
            }
        )
    result = audit_evidence_completeness(
        summary,
        [*(evidence or []), *fact_as_evidence],
        enriched_calcs,
    )
    # topic 类 requirement（无 metric）
    evidence_rows = [_as_dict(item) for item in evidence or []]
    for item in parsed.requirements:
        if not item.required or item.metric or not item.topic:
            continue
        blob = " ".join(
            str(row.get("content") or "")
            + str((row.get("metadata") or {}).get("topic") or "")
            for row in evidence_rows
        ).lower()
        topic = str(item.topic).lower()
        aliases = {
            "competition": ("competition", "竞争", "同行", "格局"),
            "industry_change": ("industry", "行业", "产业"),
            "policy": ("policy", "政策", "监管"),
        }
        keys = aliases.get(topic, (topic,))
        if not any(k in blob for k in keys):
            result.missing_fields.append(
                MissingField(
                    code="missing_source",
                    entity=item.company or item.entity,
                    ticker=item.entity if str(item.entity).isdigit() else None,
                    source=item.topic,
                    detail=f"缺少主题材料：{item.topic}",
                )
            )
    counts = Counter(field.code for field in result.missing_fields)
    result.coverage.missing_by_reason = dict(counts)
    result.coverage.complete = not result.missing_fields
    if result.coverage.total_cells:
        # 保持原 ratio；若仅 topic 缺口则下调 complete
        pass
    return result


def audit_evidence_completeness(
    requirement: ResearchRequirement | dict[str, Any] | None,
    evidence: list[dict[str, Any] | Any] | None = None,
    calculations: list[dict[str, Any] | Any] | None = None,
) -> EvidenceCompletenessResult:
    """审计 entity×metric×period，并返回稳定的 coverage/missing_fields。"""
    # RequirementSchema 形态：含 requirements 列表
    if isinstance(requirement, dict) and "requirements" in requirement and (
        "question_type" in requirement or "research_question" in requirement
    ):
        return audit_requirement_schema(requirement, evidence, calculations)

    req = (
        requirement
        if isinstance(requirement, ResearchRequirement)
        else ResearchRequirement.model_validate(requirement or {})
    )
    entities = [item.model_dump() for item in req.entities]
    if not entities and req.tickers:
        entities = [{"name": ticker, "ticker": ticker} for ticker in req.tickers]
    evidence_rows = [_as_dict(item) for item in evidence or []]
    calculation_rows = [_as_dict(item) for item in calculations or []]
    all_rows = [*evidence_rows, *calculation_rows]
    periods = list(req.periods or [""])
    metrics = list(req.required_metrics)
    missing: list[MissingField] = []
    covered_cells = 0
    total_cells = len(entities) * len(metrics) * len(periods)

    for index, entity in enumerate(entities):
        name, ticker = _entity_key(entity)
        entity_evidence = [
            row
            for row in evidence_rows
            if _matches_entity(row, entity, single_entity=len(entities) == 1)
        ]
        entity_rows = [
            row
            for row in all_rows
            if _matches_entity(row, entity, single_entity=len(entities) == 1)
        ]
        if not entity_evidence:
            code: MissingCode = "missing_peer" if index > 0 else "missing_source"
            missing.append(
                MissingField(
                    code=code,
                    entity=name,
                    ticker=ticker or None,
                    detail="对比实体无证据" if code == "missing_peer" else "实体无证据",
                )
            )
        for source in req.required_sources:
            if entity_evidence and not any(
                _source_matches(source.lower(), _record_source(row))
                for row in entity_evidence
            ):
                missing.append(
                    MissingField(
                        code="missing_source",
                        entity=name,
                        ticker=ticker or None,
                        source=source,
                        detail=f"缺少要求来源：{source}",
                    )
                )

        facts = _facts_by_period(entity_rows)
        available_periods = {period for period in facts if period}
        for metric in metrics:
            history_periods = {
                p
                for p in available_periods
                if _RAW_DEPENDENCIES.get(metric, (metric,))[0]
                in (facts.get(p) or set())
            }
            history_missing = metric in _HISTORY_METRICS and len(history_periods) < 2
            if history_missing:
                missing.append(
                    MissingField(
                        code="insufficient_history",
                        entity=name,
                        ticker=ticker or None,
                        metric=metric,
                        detail=f"{metric} 至少需要两个期间",
                    )
                )
            # PE/PB：当前快照有值即覆盖全部要求期（无历史价时不逐年强求）
            if metric in _SNAPSHOT_METRICS:
                if any(
                    _metric_covered(metric, p, facts)
                    for p in list(facts.keys()) + [""]
                ):
                    covered_cells += len(periods) if periods else 1
                    continue
            for period in periods:
                if _metric_covered(metric, period, facts) and not history_missing:
                    covered_cells += 1
                    continue
                code: MissingCode = (
                    "missing_period"
                    if period and available_periods and period not in available_periods
                    else "missing_metric"
                )
                missing.append(
                    MissingField(
                        code=code,
                        entity=name,
                        ticker=ticker or None,
                        metric=metric,
                        period=period or None,
                        detail=f"{name} 的 {metric} 在 {period or '未指定期间'} 不完整",
                    )
                )

    counts = Counter(item.code for item in missing)
    ratio = covered_cells / total_cells if total_cells else (1.0 if not missing else 0.0)
    coverage = CoverageSummary(
        total_cells=total_cells,
        covered_cells=covered_cells,
        ratio=round(ratio, 4),
        complete=not missing,
        missing_by_reason=dict(counts),
    )
    return EvidenceCompletenessResult(coverage=coverage, missing_fields=missing)
