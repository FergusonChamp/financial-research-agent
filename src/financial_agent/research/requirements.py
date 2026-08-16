"""字段级 Requirement Schema：回答“需要哪些数据才能答完问题”。"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from financial_agent.evidence.schemas import (
    DateRange,
    EntityRef,
    ResearchRequirement,
)
from financial_agent.executor.capabilities import (
    VALUATION_METRICS,
    normalize_metric,
)
from financial_agent.research.framework import ResearchFramework


class RequirementItem(BaseModel):
    entity: str  # ticker 优先
    company: str | None = None
    metric: str | None = None
    periods: list[str] = Field(default_factory=list)
    topic: str | None = None
    evidence_type: str | None = None
    required: bool = True
    dimension: str | None = None
    # Capability Mapping 扩展（可选，向后兼容）
    id: str | None = None
    requirement_type: str | None = None
    capability_id: str | None = None
    executor: str | None = None
    status: str = "pending"  # pending|assigned|unsupported|executed|fact_available|failed


class RequirementSchema(BaseModel):
    question_type: str
    research_question: str
    requirements: list[RequirementItem] = Field(default_factory=list)


def _periods(period: DateRange | None) -> list[str]:
    if period is None:
        return []
    start, end = str(period.start or "")[:4], str(period.end or "")[:4]
    if start.isdigit() and end.isdigit() and int(start) <= int(end):
        years = [str(y) for y in range(int(start), int(end) + 1)]
        return years[-5:] if len(years) > 5 else years
    label = str(period.label or "").strip()
    return [label] if label else []


def _entity_code(ref: EntityRef) -> tuple[str, str]:
    ticker = str(ref.ticker or "").zfill(6) if ref.ticker else ""
    return ticker or ref.name, ref.name


def infer_requirement_type(item: RequirementItem | dict[str, Any]) -> str:
    """推导 requirement_type。"""
    if isinstance(item, dict):
        metric = item.get("metric")
        topic = item.get("topic")
        explicit = item.get("requirement_type")
    else:
        metric = item.metric
        topic = item.topic
        explicit = item.requirement_type
    if explicit:
        return str(explicit)
    if topic and not metric:
        return "research_topic"
    if not metric:
        return "research_topic"
    norm = normalize_metric(str(metric)) or str(metric)
    if norm in VALUATION_METRICS:
        return "valuation_metric"
    # 派生指标：可执行计算集（含依赖原料的 ratios）
    from financial_agent.research.capabilities.catalog import DERIVED_METRICS, RAW_FACT_METRICS

    if norm in DERIVED_METRICS:
        return "derived_metric"
    if norm in RAW_FACT_METRICS:
        return "financial_metric"
    return "financial_metric"


def make_requirement_id(
    *,
    entity: str,
    metric: str | None = None,
    topic: str | None = None,
    period: str | None = None,
) -> str:
    key = metric or topic or "req"
    parts = [str(entity or "unknown"), str(key)]
    if period:
        parts.append(str(period))
    return ".".join(parts)


def ensure_requirement_ids(schema: RequirementSchema) -> RequirementSchema:
    """为缺失 id / requirement_type 的条目补齐。"""
    updated: list[RequirementItem] = []
    seen: set[str] = set()
    for item in schema.requirements:
        req_type = item.requirement_type or infer_requirement_type(item)
        period = ""
        if item.periods:
            # 多期共用一个 requirement 单元格时用起止年
            years = [p for p in item.periods if p]
            if len(years) == 1:
                period = years[0]
            elif years:
                period = f"{years[0]}-{years[-1]}"
        req_id = item.id or make_requirement_id(
            entity=item.entity,
            metric=normalize_metric(item.metric) if item.metric else None,
            topic=item.topic,
            period=period or None,
        )
        base = req_id
        n = 1
        while req_id in seen:
            req_id = f"{base}#{n}"
            n += 1
        seen.add(req_id)
        updated.append(
            item.model_copy(update={"id": req_id, "requirement_type": req_type})
        )
    return schema.model_copy(update={"requirements": updated})


def framework_to_requirements(framework: ResearchFramework | dict[str, Any]) -> RequirementSchema:
    """把 Framework 展开为 entity×metric×period / topic 单元格。"""
    fw = (
        framework
        if isinstance(framework, ResearchFramework)
        else ResearchFramework.model_validate(framework or {})
    )
    periods = _periods(fw.period)
    if not periods:
        periods = [""]
    entities = list(fw.entities) or [EntityRef(name="", ticker=None)]
    items: list[RequirementItem] = []
    multi = len(entities) > 1

    for dim in fw.dimensions:
        for ref in entities:
            code, company = _entity_code(ref)
            for metric in dim.required_metrics:
                norm = normalize_metric(metric) or metric
                req_type = infer_requirement_type(
                    RequirementItem(entity=code, metric=norm)
                )
                if multi and req_type in {"financial_metric", "derived_metric"}:
                    req_type = "peer_metric"
                items.append(
                    RequirementItem(
                        entity=code,
                        company=company or None,
                        metric=norm,
                        periods=list(periods),
                        required=True,
                        dimension=dim.name,
                        evidence_type=(dim.required_evidence_types or [None])[0],
                        requirement_type=req_type,
                    )
                )
            for metric in dim.optional_metrics:
                norm = normalize_metric(metric) or metric
                req_type = infer_requirement_type(
                    RequirementItem(entity=code, metric=norm)
                )
                items.append(
                    RequirementItem(
                        entity=code,
                        company=company or None,
                        metric=norm,
                        periods=list(periods),
                        required=False,
                        dimension=dim.name,
                        evidence_type=(dim.required_evidence_types or [None])[0],
                        requirement_type=req_type,
                    )
                )
            for topic in dim.required_topics:
                items.append(
                    RequirementItem(
                        entity=code,
                        company=company or None,
                        topic=topic,
                        required=True,
                        dimension=dim.name,
                        evidence_type=(dim.required_evidence_types or [None])[0],
                        requirement_type="research_topic",
                    )
                )
            for evidence_type in dim.required_evidence_types:
                if dim.required_metrics or dim.required_topics:
                    continue
                items.append(
                    RequirementItem(
                        entity=code,
                        company=company or None,
                        evidence_type=evidence_type,
                        required=True,
                        dimension=dim.name,
                        requirement_type="research_topic",
                    )
                )

    schema = RequirementSchema(
        question_type=fw.question_type,
        research_question=fw.research_question,
        requirements=items,
    )
    return ensure_requirement_ids(schema)


def requirements_to_summary(
    schema: RequirementSchema | dict[str, Any],
) -> ResearchRequirement:
    """汇总为现有 ResearchRequirement 摘要视图。"""
    parsed = (
        schema
        if isinstance(schema, RequirementSchema)
        else RequirementSchema.model_validate(schema or {})
    )
    entities: list[EntityRef] = []
    seen: set[str] = set()
    metrics: list[str] = []
    topics: list[str] = []
    periods: list[str] = []
    sources: list[str] = []
    for item in parsed.requirements:
        if item.required is False:
            continue
        key = item.entity
        if key and key not in seen:
            seen.add(key)
            entities.append(
                EntityRef(
                    name=item.company or item.entity,
                    ticker=item.entity if item.entity.isdigit() else None,
                )
            )
        if item.metric and item.metric not in metrics:
            metrics.append(item.metric)
        if item.topic and item.topic not in topics:
            topics.append(item.topic)
        if item.dimension and item.dimension not in topics:
            topics.append(item.dimension)
        for period in item.periods:
            if period and period not in periods:
                periods.append(period)
        if item.evidence_type and item.evidence_type not in sources:
            sources.append(item.evidence_type)

    tickers = [e.ticker for e in entities if e.ticker]
    comparison = list(metrics) if len(entities) > 1 else []
    return ResearchRequirement(
        entities=entities,
        tickers=tickers,
        topics=list(dict.fromkeys(topics)),
        required_metrics=metrics,
        periods=periods,
        comparison_dimensions=comparison,
        required_sources=sources,
    )


def missing_field_labels(missing_fields: list[dict[str, Any] | Any]) -> list[str]:
    labels: list[str] = []
    for item in missing_fields:
        payload = item.model_dump() if hasattr(item, "model_dump") else dict(item or {})
        ticker = str(payload.get("ticker") or payload.get("entity") or "")
        metric = str(payload.get("metric") or payload.get("topic") or "")
        if ticker and metric:
            labels.append(f"{ticker}.{metric}")
        elif metric:
            labels.append(metric)
        elif ticker:
            labels.append(ticker)
    return labels
