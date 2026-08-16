"""按 question_type 提供可扩展研究维度模板（非公司专用）。"""

from __future__ import annotations

from financial_agent.research.framework import ResearchDimension

# question_type → 维度模板
FRAMEWORK_TEMPLATES: dict[str, list[ResearchDimension]] = {
    "company_investment_analysis": [
        ResearchDimension(
            name="growth",
            objective="判断未来增长持续性",
            required_metrics=["revenue", "revenue_growth", "cagr"],
            optional_metrics=["volume_growth", "price_growth"],
            required_evidence_types=["annual_report"],
        ),
        ResearchDimension(
            name="profitability",
            objective="判断盈利能力和护城河",
            required_metrics=["gross_margin", "net_margin", "roe"],
            optional_metrics=["roa", "ocf"],
            required_evidence_types=["annual_report"],
        ),
        ResearchDimension(
            name="valuation",
            objective="判断估值是否合理",
            required_metrics=["pe", "pb"],
            optional_metrics=["historical_valuation"],
            required_evidence_types=["announcement", "annual_report"],
        ),
        ResearchDimension(
            name="risk",
            objective="识别投资风险",
            required_topics=["industry_change", "competition", "policy"],
            required_evidence_types=["announcement", "research"],
        ),
    ],
    "peer_comparison": [
        ResearchDimension(
            name="profitability",
            objective="同口径比较盈利能力",
            required_metrics=["gross_margin", "net_margin", "roe"],
            required_evidence_types=["annual_report"],
        ),
        ResearchDimension(
            name="growth",
            objective="同口径比较增长差异",
            required_metrics=["revenue", "revenue_growth", "cagr"],
            required_evidence_types=["annual_report"],
        ),
        ResearchDimension(
            name="valuation",
            objective="同口径比较估值水平",
            required_metrics=["pe", "pb"],
            optional_metrics=["net_margin"],
            required_evidence_types=["announcement", "annual_report"],
        ),
    ],
    "competition_analysis": [
        ResearchDimension(
            name="competition",
            objective="识别竞争格局与可比同行",
            required_topics=["competition", "industry_change"],
            required_evidence_types=["research", "annual_report"],
        ),
        ResearchDimension(
            name="profitability",
            objective="用盈利指标对照竞争地位",
            required_metrics=["gross_margin", "net_margin", "revenue"],
            required_evidence_types=["annual_report"],
        ),
        ResearchDimension(
            name="growth",
            objective="用增长指标对照竞争动态",
            required_metrics=["revenue_growth", "cagr"],
            required_evidence_types=["annual_report"],
        ),
    ],
    "growth_analysis": [
        ResearchDimension(
            name="growth",
            objective="刻画营收增长趋势与持续性",
            required_metrics=["revenue", "revenue_growth", "cagr"],
            required_evidence_types=["annual_report"],
        ),
        ResearchDimension(
            name="profitability",
            objective="增长是否伴随盈利质量",
            required_metrics=["net_margin"],
            optional_metrics=["gross_margin", "ocf"],
            required_evidence_types=["annual_report"],
        ),
    ],
    "valuation_analysis": [
        ResearchDimension(
            name="valuation",
            objective="判断估值水平是否合理",
            required_metrics=["pe", "pb"],
            required_evidence_types=["announcement", "annual_report"],
        ),
        ResearchDimension(
            name="growth",
            objective="估值需对照增长背景",
            required_metrics=["revenue_growth", "cagr"],
            required_evidence_types=["annual_report"],
        ),
        ResearchDimension(
            name="profitability",
            objective="估值需对照盈利能力",
            required_metrics=["net_margin", "roe"],
            required_evidence_types=["annual_report"],
        ),
    ],
    "financials_analysis": [
        ResearchDimension(
            name="financials",
            objective="梳理核心财务事实与趋势",
            required_metrics=["revenue", "net_profit", "revenue_growth", "net_margin"],
            optional_metrics=["gross_margin", "roe", "ocf"],
            required_evidence_types=["annual_report"],
        )
    ],
    "profitability_analysis": [
        ResearchDimension(
            name="profitability",
            objective="判断盈利能力结构",
            required_metrics=["gross_margin", "net_margin", "roe"],
            optional_metrics=["roa", "ocf"],
            required_evidence_types=["annual_report"],
        )
    ],
}


def template_for(question_type: str) -> list[ResearchDimension]:
    dims = FRAMEWORK_TEMPLATES.get(question_type) or FRAMEWORK_TEMPLATES["financials_analysis"]
    # 返回拷贝，避免调用方修改模板
    return [d.model_copy(deep=True) for d in dims]
