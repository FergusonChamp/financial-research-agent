"""内置研究能力目录（复用 executor metric SSOT）。"""

from __future__ import annotations

from financial_agent.executor.capabilities import (
    EXECUTABLE_METRICS,
    VALUATION_METRICS,
)
from financial_agent.research.capabilities.registry import CapabilityRegistry
from financial_agent.research.capabilities.schema import ResearchCapability

# 可直接从披露/行情拿到的原料字段
RAW_FACT_METRICS: frozenset[str] = frozenset(
    {
        "revenue",
        "net_profit",
        "gross_profit",
        "equity",
        "total_assets",
        "total_liabilities",
        "operating_cash_flow",
        "investing_cash_flow",
        "eps",
        "book_value_per_share",
        "price",
        "gross_margin",
        "net_margin",
        "roe",
        "roa",
    }
)

# 定性 topic 白名单；不在此列且无 metric 时视为 unsupported
SUPPORTED_RESEARCH_TOPICS: frozenset[str] = frozenset(
    {
        "competition",
        "industry_change",
        "policy",
        "risk",
        "business_quality",
        "industry",
    }
)

DERIVED_METRICS: frozenset[str] = frozenset(EXECUTABLE_METRICS) - VALUATION_METRICS


def build_default_registry() -> CapabilityRegistry:
    registry = CapabilityRegistry()
    retrieval_metrics = sorted(RAW_FACT_METRICS)
    calc_metrics = sorted(DERIVED_METRICS)
    valuation_metrics = sorted(VALUATION_METRICS)
    topics = sorted(SUPPORTED_RESEARCH_TOPICS)

    registry.register(
        ResearchCapability(
            id="financial_metric_retrieval",
            name="Financial Metric Retrieval",
            description="检索并结构化财务披露指标",
            requirement_types=["financial_metric", "peer_metric"],
            supported_metrics=retrieval_metrics,
            executor="research",
            task_type="retrieval",
            data_sources=["ashare_financial_provider"],
            output_types=["Evidence", "FinancialFact"],
        )
    )
    registry.register(
        ResearchCapability(
            id="financial_metric_calculation",
            name="Financial Metric Calculation",
            description="基于 Fact 计算派生财务指标",
            requirement_types=["derived_metric"],
            supported_metrics=calc_metrics,
            executor="financial",
            task_type="calculation",
            data_sources=["fact_table"],
            output_types=["CalculationResult", "Claim", "FinancialFact"],
        )
    )
    registry.register(
        ResearchCapability(
            id="valuation_snapshot",
            name="Valuation Snapshot",
            description="PE/PB 等估值快照",
            requirement_types=["valuation_metric"],
            supported_metrics=valuation_metrics,
            executor="valuation",
            task_type="valuation",
            data_sources=["ashare_market_provider", "fact_table"],
            output_types=["CalculationResult", "Claim"],
        )
    )
    registry.register(
        ResearchCapability(
            id="qualitative_topic_research",
            name="Qualitative Topic Research",
            description="有限集定性主题检索",
            requirement_types=["research_topic"],
            supported_topics=topics,
            executor="research",
            task_type="research",
            data_sources=["financial_retrieval"],
            output_types=["Evidence", "Claim"],
        )
    )
    registry.register(
        ResearchCapability(
            id="peer_financial_comparison",
            name="Peer Financial Comparison",
            description="多主体同口径财务对比",
            requirement_types=["peer_metric"],
            supported_metrics=sorted(RAW_FACT_METRICS | DERIVED_METRICS),
            executor="financial",
            task_type="calculation",
            data_sources=["ashare_financial_provider", "fact_table"],
            output_types=["PeerComparisonMatrix", "CalculationResult", "Claim"],
            confidence=0.95,
        )
    )
    return registry


__all__ = [
    "DERIVED_METRICS",
    "RAW_FACT_METRICS",
    "SUPPORTED_RESEARCH_TOPICS",
    "build_default_registry",
]
