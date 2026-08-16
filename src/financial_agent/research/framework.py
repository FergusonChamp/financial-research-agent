"""Research Framework：描述研究问题需要覆盖的维度。"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from financial_agent.evidence.schemas import DateRange, EntityRef
from financial_agent.executor.capabilities import normalize_metric


class ResearchDimension(BaseModel):
    name: str
    objective: str = ""
    required_metrics: list[str] = Field(default_factory=list)
    optional_metrics: list[str] = Field(default_factory=list)
    required_evidence_types: list[str] = Field(default_factory=list)
    required_topics: list[str] = Field(default_factory=list)


class ResearchFramework(BaseModel):
    research_question: str
    question_type: str = "financials_analysis"
    dimensions: list[ResearchDimension] = Field(default_factory=list)
    entities: list[EntityRef] = Field(default_factory=list)
    period: DateRange | None = None


def infer_question_type_for_framework(
    query: str,
    *,
    focus_areas: list[str] | None = None,
    compare_entities: list[Any] | None = None,
) -> str:
    """按问题类型（非公司）选择 Framework 模板。"""
    from financial_agent.planner.intent import is_comparison_query

    focus = set(focus_areas or [])
    text = query or ""
    if compare_entities or is_comparison_query(text) or "peer_comparison" in focus:
        return "peer_comparison"
    if "competition" in focus or any(k in text for k in ("竞争", "格局", "市占", "同行")):
        return "competition_analysis"
    if any(k in text for k in ("投资价值", "值不值得买", "是否值得投资", "投资建议")):
        return "company_investment_analysis"
    if "valuation" in focus and "growth" not in focus and "profitability" not in focus:
        return "valuation_analysis"
    if focus <= {"growth"} or (
        "growth" in focus and not ({"valuation", "profitability", "competition"} & focus)
    ):
        if any(k in text for k in ("增长", "营收", "收入趋势", "成长")):
            return "growth_analysis"
    if focus <= {"profitability"} or (
        "profitability" in focus and "valuation" not in focus and "growth" not in focus
    ):
        return "profitability_analysis"
    if "valuation" in focus and ({"growth", "profitability"} & focus):
        return "company_investment_analysis"
    if {"growth", "profitability", "valuation"} & focus:
        # 多焦点但非明确投资价值措辞时，仍用投资分析框架更完整
        if "risk" in focus or "业务" in text:
            return "company_investment_analysis"
    return "financials_analysis"


def _normalize_metric_list(metrics: list[str]) -> list[str]:
    out: list[str] = []
    for raw in metrics:
        # revenue/net_profit 等原始事实字段保留
        if raw in {
            "revenue",
            "net_profit",
            "gross_profit",
            "equity",
            "total_assets",
            "volume_growth",
            "price_growth",
            "historical_valuation",
        }:
            if raw not in out:
                out.append(raw)
            continue
        normalized = normalize_metric(raw) or raw
        if normalized and normalized not in out:
            out.append(normalized)
    return out


def build_research_framework(
    *,
    query: str,
    entities: list[EntityRef] | list[dict[str, Any]] | None = None,
    compare_entities: list[EntityRef] | list[dict[str, Any]] | None = None,
    period: DateRange | dict[str, Any] | None = None,
    focus_areas: list[str] | None = None,
    question_type: str | None = None,
) -> ResearchFramework:
    """从问题与实体构建可扩展 ResearchFramework。"""
    from financial_agent.planner.intent import infer_focus_areas
    from financial_agent.research.templates import template_for

    focus = list(focus_areas or infer_focus_areas(query))
    ent_models: list[EntityRef] = []
    for item in [*(entities or []), *(compare_entities or [])]:
        ref = item if isinstance(item, EntityRef) else EntityRef.model_validate(item)
        key = (ref.name, ref.ticker or "")
        if key not in {(e.name, e.ticker or "") for e in ent_models}:
            ent_models.append(ref)

    qtype = question_type or infer_question_type_for_framework(
        query, focus_areas=focus, compare_entities=compare_entities
    )
    period_model = (
        period
        if isinstance(period, DateRange)
        else DateRange.model_validate(period or {})
    )
    dimensions = template_for(qtype)
    for dim in dimensions:
        dim.required_metrics = _normalize_metric_list(dim.required_metrics)
        dim.optional_metrics = _normalize_metric_list(dim.optional_metrics)

    return ResearchFramework(
        research_question=query,
        question_type=qtype,
        dimensions=dimensions,
        entities=ent_models,
        period=period_model,
    )


def framework_dimension_names(framework: ResearchFramework | dict[str, Any]) -> list[str]:
    fw = (
        framework
        if isinstance(framework, ResearchFramework)
        else ResearchFramework.model_validate(framework or {})
    )
    return [d.name for d in fw.dimensions]
