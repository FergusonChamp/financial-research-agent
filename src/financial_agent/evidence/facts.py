"""可追溯财务事实层：FinancialFact / FinancialStatement。"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

StatementType = Literal["income", "balance", "cash_flow", "abstract", "market"]


class FinancialFact(BaseModel):
    """标准化财务事实，可回溯到 Evidence。"""

    id: str
    ticker: str
    company: str
    statement: StatementType
    field: str
    period: str
    report_type: str = "annual"  # annual | quarterly | interim
    consolidation: str = "consolidated"  # consolidated | parent
    value: float
    unit: str = "亿元"
    currency: str = "CNY"
    source_evidence_id: str | None = None
    page: str | int | None = None
    provider: str = "akshare"
    as_of: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class FinancialStatement(BaseModel):
    ticker: str
    company: str
    statement: StatementType
    period: str
    report_type: str = "annual"
    facts: list[FinancialFact] = Field(default_factory=list)


# 内部字段 → Evidence.metadata 字段
FACT_TO_META: dict[str, str] = {
    "revenue": "revenue",
    "operating_revenue": "revenue",
    "total_operating_revenue": "revenue",
    "gross_profit": "gross_profit",
    "net_profit": "net_profit",
    "profit_attributable_to_parent": "net_profit",
    "total_assets": "total_assets",
    "total_liabilities": "total_liabilities",
    "equity": "equity",
    "shareholders_equity": "equity",
    "equity_attributable_to_parent": "equity",
    "operating_cash_flow": "operating_cash_flow",
    "net_operating_cash_flow": "operating_cash_flow",
    "investing_cash_flow": "investing_cash_flow",
    "net_investing_cash_flow": "investing_cash_flow",
    "eps": "eps",
    "basic_eps": "eps",
    "book_value_per_share": "book_value_per_share",
    "bps": "book_value_per_share",
    "price": "price",
    "peer_pe": "peer_pe",
    "peer_pb": "peer_pb",
    "gross_margin": "gross_margin",
    "net_margin": "net_margin",
    "roe": "roe",
    "roa": "roa",
    "debt_ratio": "debt_ratio",
    "pe": "pe",
    "pb": "pb",
}


def facts_to_metadata(facts: list[FinancialFact]) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    for f in facts:
        key = FACT_TO_META.get(f.field, f.field)
        meta[key] = f.value
    return meta
