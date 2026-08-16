"""Evidence → FinancialFact → FactTable 构建器（非第二套 Fact 模型）。"""

from __future__ import annotations

from typing import Iterable
from uuid import uuid4

from financial_agent.analysis.financial_extractor import extract_metrics_from_evidence
from financial_agent.evidence.fact_table import FactTable, build_fact_table
from financial_agent.evidence.facts import FinancialFact
from financial_agent.evidence.schemas import CalculationResult, Evidence
from financial_agent.executor.capabilities import normalize_metric

_STRUCTURED_KEYS = (
    ("revenue", "revenue", "亿元", "income"),
    ("net_profit", "net_profit", "亿元", "income"),
    ("gross_profit", "gross_profit", "亿元", "income"),
    ("equity", "equity", "亿元", "balance"),
    ("total_assets", "total_assets", "亿元", "balance"),
    ("total_liabilities", "total_liabilities", "亿元", "balance"),
    ("operating_cash_flow", "operating_cash_flow", "亿元", "cash_flow"),
    ("investing_cash_flow", "investing_cash_flow", "亿元", "cash_flow"),
    ("eps", "eps", "元", "abstract"),
    ("book_value_per_share", "book_value_per_share", "元", "abstract"),
    ("price", "price", "元", "market"),
    ("gross_margin", "gross_margin", "%", "abstract"),
    ("net_margin", "net_margin", "%", "abstract"),
    ("roe", "roe", "%", "abstract"),
    ("roa", "roa", "%", "abstract"),
    ("pe", "pe", "x", "market"),
    ("pb", "pb", "x", "market"),
)


def evidence_to_facts(evidence: Iterable[Evidence]) -> list[FinancialFact]:
    """优先 metadata 结构化字段；必要时用 extractor 生成 Fact（供 Calculator 消费）。"""
    items = list(evidence or [])
    out: list[FinancialFact] = []
    seen: set[tuple[str, str, str]] = set()

    for item in items:
        meta = dict(item.metadata or {})
        ticker = str(
            meta.get("subject_ticker")
            or meta.get("peer_ticker")
            or meta.get("ticker")
            or ""
        )
        company = str(
            meta.get("subject_company")
            or meta.get("peer_name")
            or meta.get("company")
            or ticker
        )
        period = str(item.period or meta.get("period") or "")
        provider = str(meta.get("provider") or "")
        for key, field, unit, statement in _STRUCTURED_KEYS:
            if meta.get(key) is None:
                continue
            try:
                value = float(meta[key])
            except (TypeError, ValueError):
                continue
            metric = normalize_metric(field) or field
            dedupe = (ticker.zfill(6) if ticker else "", metric, period)
            if dedupe in seen:
                continue
            seen.add(dedupe)
            out.append(
                FinancialFact(
                    id=f"fact_{uuid4().hex[:10]}",
                    ticker=ticker.zfill(6) if ticker else "",
                    company=company,
                    statement=statement,  # type: ignore[arg-type]
                    field=metric,
                    period=period,
                    value=value,
                    unit=unit,
                    source_evidence_id=item.id,
                    provider=provider or "akshare",
                    page=item.page,
                )
            )
        for raw in meta.get("facts") or []:
            if not isinstance(raw, dict) or raw.get("value") is None:
                continue
            try:
                fact = FinancialFact.model_validate(
                    {
                        **raw,
                        "id": raw.get("id") or f"fact_{uuid4().hex[:10]}",
                        "ticker": raw.get("ticker") or ticker,
                        "company": raw.get("company") or company,
                        "source_evidence_id": raw.get("source_evidence_id") or item.id,
                    }
                )
            except Exception:  # noqa: BLE001
                continue
            dedupe = (fact.ticker, fact.field, fact.period)
            if dedupe in seen:
                continue
            seen.add(dedupe)
            out.append(fact)

    # metadata 不足时：extractor 文本/结构化结果转为 Fact（仍不让 Calculator 读 content）
    if not out and items:
        for row in extract_metrics_from_evidence(items):
            metric = normalize_metric(row.metric) or row.metric
            dedupe = (row.ticker, metric, str(row.period or ""))
            if dedupe in seen:
                continue
            seen.add(dedupe)
            out.append(
                FinancialFact(
                    id=f"fact_{uuid4().hex[:10]}",
                    ticker=row.ticker,
                    company=row.company or row.ticker,
                    statement="abstract",
                    field=metric,
                    period=str(row.period or ""),
                    value=float(row.value),
                    unit=row.unit,
                    currency=row.currency,
                    source_evidence_id=row.source_evidence_id,
                    provider="extractor",
                )
            )
    return out


def ensure_fact_table(
    evidence: Iterable[Evidence] | None = None,
    calculations: Iterable[CalculationResult] | None = None,
) -> FactTable:
    """构建供 Calculator / Report 使用的 FactTable。"""
    facts = evidence_to_facts(list(evidence or []))
    table = FactTable()
    for fact in facts:
        table.upsert_financial_fact(fact)
    if calculations:
        table.ingest_calculations(calculations)
    # 若无事实但仍有 evidence metadata，走通用 ingest 兜底
    if len(table) == 0 and evidence:
        return build_fact_table(evidence=evidence, calculations=calculations)
    return table


def fact_series(
    table: FactTable,
    *,
    metric: str,
    ticker: str | None = None,
) -> list[tuple[str, float, str | None]]:
    """返回 (period, value, evidence_id) 按期间排序。"""
    metric_norm = normalize_metric(metric) or metric
    ticker_norm = str(ticker or "").zfill(6) if ticker else None
    rows: list[tuple[str, float, str | None]] = []
    for fact in table.list_facts():
        if fact.metric != metric_norm and fact.metric != metric:
            continue
        if ticker_norm and fact.ticker and fact.ticker != ticker_norm:
            continue
        if not fact.period:
            continue
        rows.append((str(fact.period), float(fact.value), fact.source_evidence_id))
    rows.sort(key=lambda item: item[0])
    # 去重 period
    seen: set[str] = set()
    unique: list[tuple[str, float, str | None]] = []
    for period, value, eid in rows:
        if period in seen:
            continue
        seen.add(period)
        unique.append((period, value, eid))
    return unique
