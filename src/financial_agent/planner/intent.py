"""从用户问题推断研究意图焦点。"""

from __future__ import annotations

import re
from typing import Any

from financial_agent.evidence.schemas import (
    DateRange,
    EntityRef,
    ResearchRequirement,
)
from financial_agent.executor.capabilities import METRIC_ALIASES, normalize_metric

_COMPARE_KEYS = ("比较", "对比", "相较", "相比", "差异", "vs", "VS", "versus")

_FOCUS_METRICS: dict[str, tuple[str, ...]] = {
    "financials": ("revenue_growth", "margin"),
    "growth": ("revenue_growth", "cagr"),
    "profitability": ("net_margin", "gross_margin", "roe"),
    "valuation": ("pe", "pb"),
    "bank_metrics": ("npl_ratio", "capital_adequacy", "nim", "provision_coverage"),
    "peer_comparison": ("revenue_growth", "net_margin", "roe"),
}

_QUERY_METRIC_ALIASES: dict[str, str] = {
    "营收增速": "sales_growth",
    "收入增速": "sales_growth",
    "复合增速": "revenue_cagr",
    "净利率": "net_profit_margin",
    "毛利率": "gross_profit_margin",
    "市盈率": "pe_ratio",
    "市净率": "pb_ratio",
    "资产负债率": "debt_ratio",
    "经营现金流": "operating_cash_flow",
    "自由现金流": "free_cash_flow",
    "ROE": "roe",
    "ROA": "roa",
}


def _periods_from_range(period: DateRange | dict[str, Any] | None) -> list[str]:
    value = period if isinstance(period, DateRange) else DateRange.model_validate(period or {})
    start, end = str(value.start or "")[:4], str(value.end or "")[:4]
    if start.isdigit() and end.isdigit() and int(start) <= int(end):
        return [str(year) for year in range(int(start), int(end) + 1)]
    label = str(value.label or "").strip()
    return [label] if label else []


def build_research_requirement(
    *,
    query: str,
    entities: list[EntityRef] | list[dict[str, Any]],
    compare_entities: list[EntityRef] | list[dict[str, Any]] | None = None,
    period: DateRange | dict[str, Any] | None = None,
    focus_areas: list[str] | None = None,
) -> ResearchRequirement:
    """Framework → RequirementSchema → 摘要 ResearchRequirement。"""
    from financial_agent.research.framework import build_research_framework
    from financial_agent.research.requirements import (
        framework_to_requirements,
        requirements_to_summary,
    )

    focus = list(focus_areas or infer_focus_areas(query))
    framework = build_research_framework(
        query=query,
        entities=entities,
        compare_entities=compare_entities,
        period=period,
        focus_areas=focus,
    )
    schema = framework_to_requirements(framework)
    summary = requirements_to_summary(schema)

    # 查询显式点名的指标并入摘要（兼容旧行为）
    text = query or ""
    for alias, capability_alias in _QUERY_METRIC_ALIASES.items():
        if alias.lower() in text.lower():
            normalized = normalize_metric(capability_alias)
            if normalized and normalized not in summary.required_metrics:
                summary.required_metrics.append(normalized)
    for alias in METRIC_ALIASES:
        if re.search(
            rf"(?<![a-z0-9_]){re.escape(alias)}(?![a-z0-9_])",
            text,
            re.IGNORECASE,
        ):
            normalized = normalize_metric(alias)
            if normalized and normalized not in summary.required_metrics:
                summary.required_metrics.append(normalized)

    # focus 中的旧映射指标兜底合并
    for area in focus:
        for metric in _FOCUS_METRICS.get(area, ()):
            normalized = normalize_metric(metric)
            if normalized and normalized not in summary.required_metrics:
                summary.required_metrics.append(normalized)

    if not summary.topics:
        summary.topics = list(dict.fromkeys(focus))
    return summary


def is_comparison_query(query: str) -> bool:
    """是否为双公司或多公司横向比较问题。"""
    text = query or ""
    if any(key in text for key in _COMPARE_KEYS):
        return True
    return bool(
        re.search(r"(?:和|与).{1,24}(?:盈利|利润|营收|财务|估值|增长|能力)", text)
    )


def infer_focus_areas(query: str) -> list[str]:
    """按问题关键词推断 focus_areas，不盲目默认估值分析。"""
    text = query or ""
    focus: list[str] = []
    keyword_groups = (
        ("valuation", ("估值", "PE", "PB", "市盈", "市净", "投资价值", "贵不贵")),
        ("risk", ("风险", "挑战", "下行", "压力")),
        ("growth", ("成长", "增长", "空间", "增速", "CAGR")),
        (
            "profitability",
            ("盈利", "利润", "净利率", "毛利率", "ROE", "盈利能力"),
        ),
        (
            "competition",
            ("竞争", "格局", "市占", "对手", "份额", "竞品", "行业地位", "电池业务", "竞争优势"),
        ),
        (
            "business_quality",
            (
                "经营质量",
                "业务质量",
                "护城",
                "商业模式",
                "核心竞争",
                "业务结构",
                "资产质量",
                "资本充足",
                "不良贷款",
                "净息差",
                "拨备",
            ),
        ),
        ("financials", ("财务", "年报", "财报", "营收", "收入", "资产负债表")),
        ("bank_metrics", ("资产质量", "资本充足", "不良", "净息差", "NPL", "NIM")),
    )
    for area, keywords in keyword_groups:
        if any(keyword in text for keyword in keywords):
            focus.append(area)
    if is_comparison_query(text):
        focus.append("peer_comparison")

    if not focus:
        focus = ["financials", "growth"] if any(
            key in text for key in ("分析", "研究", "怎么样", "如何")
        ) else ["financials"]
    return list(dict.fromkeys(focus))


def build_search_query(
    *,
    entity: str | None,
    user_query: str,
    task_goal: str = "",
    focus_areas: list[str] | None = None,
    peer_names: list[str] | None = None,
) -> str:
    """构造面向检索的 query：问题优先，再补任务目标与焦点关键词。"""
    company = (entity or "").strip()
    question = (user_query or "").strip()
    goal = (task_goal or "").strip()
    peers = [name.strip() for name in (peer_names or []) if name and name.strip()]
    term_map = {
        "competition": "竞争格局 市占率 行业竞争",
        "business_quality": "经营质量 业务结构 核心竞争力",
        "growth": "营业收入 增长 成长空间",
        "profitability": "净利润 盈利 利润率",
        "valuation": "估值 PE PB 市盈率",
        "risk": "风险因素 不利因素",
        "financials": "年报 财报 财务摘要",
        "peer_comparison": "毛利率 净利率 ROE 对比 比较",
        "peer_compare": "毛利率 净利率 ROE 财务摘要",
    }
    focus_terms = [
        term_map[area] for area in (focus_areas or []) if area in term_map
    ]
    parts = [
        part
        for part in (
            company,
            " ".join(peers),
            question,
            goal,
            " ".join(focus_terms),
        )
        if part
    ]
    merged = " ".join(parts)
    if len(merged) > 240:
        merged = f"{company} {' '.join(peers)} {question}"[:240].strip()
    return merged or company or "财务 年报"
