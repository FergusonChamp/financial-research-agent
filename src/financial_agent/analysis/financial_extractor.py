"""从 Evidence 文本轻量抽取结构化财务指标。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable
from uuid import uuid4

from financial_agent.evidence.schemas import (
    Evidence,
    PeerComparisonMatrix,
    PeerMetricRow,
)

_REVENUE_PATTERNS = [
    re.compile(
        r"(?P<year>20\d{2})\s*年[^。]{0,40}营业(?:总)?收入"
        r"(?P<val>\d+(?:\.\d+)?)\s*(?P<unit>亿元|万元|元)",
        re.I,
    ),
    re.compile(
        r"营业(?:总)?收入(?P<val>\d+(?:\.\d+)?)\s*(?P<unit>亿元|万元|元)"
        r"[^。]{0,30}(?P<year>20\d{2})",
        re.I,
    ),
]
_PROFIT_PATTERNS = [
    re.compile(
        r"(?P<year>20\d{2})\s*年[^。]{0,60}净利润"
        r"(?P<val>\d+(?:\.\d+)?)\s*(?P<unit>亿元|万元|元)",
        re.I,
    ),
    re.compile(
        r"净利润(?P<val>\d+(?:\.\d+)?)\s*(?P<unit>亿元|万元|元)"
        r"[^。]{0,30}(?P<year>20\d{2})",
        re.I,
    ),
]
_EPS_PATTERNS = [
    re.compile(r"(?:每股收益|EPS)[:：\s]*(?P<val>\d+(?:\.\d+)?)\s*(?P<unit>元)?", re.I)
]
_PRICE_PATTERNS = [
    re.compile(r"(?:股价|收盘价|价格)[:：\s]*(?P<val>\d+(?:\.\d+)?)\s*(?P<unit>元)?", re.I)
]
_BPS_PATTERNS = [
    re.compile(
        r"(?:每股净资产|book_value_per_share|BPS)[:：\s]*"
        r"(?P<val>\d+(?:\.\d+)?)\s*(?P<unit>元)?",
        re.I,
    )
]
_PEER_PE = re.compile(r"(?:同业PE|peer_pe)[:：\s]*(?P<val>\d+(?:\.\d+)?)", re.I)
_PEER_PB = re.compile(r"(?:同业PB|peer_pb)[:：\s]*(?P<val>\d+(?:\.\d+)?)", re.I)


@dataclass
class ExtractedMetric:
    metric: str
    period: str | None
    value: float
    currency: str
    unit: str
    source_evidence_id: str
    ticker: str = ""
    company: str = ""


def _norm_unit(unit: str | None) -> str:
    normalized = (unit or "元").strip()
    return normalized if normalized in {"亿元", "万元", "元", "x"} else "元"


def extract_metrics_from_evidence(evidence: Iterable[Evidence]) -> list[ExtractedMetric]:
    """规则抽取；不调用 LLM，优先消费 metadata 中的结构化字段。"""
    out: list[ExtractedMetric] = []
    structured_fields = (
        ("revenue", "revenue", "亿元"),
        ("net_profit", "net_profit", "亿元"),
        ("gross_profit", "gross_profit", "亿元"),
        ("equity", "equity", "亿元"),
        ("total_assets", "total_assets", "亿元"),
        ("total_liabilities", "total_liabilities", "亿元"),
        ("operating_cash_flow", "operating_cash_flow", "亿元"),
        ("investing_cash_flow", "investing_cash_flow", "亿元"),
        ("eps", "eps", "元"),
        ("book_value_per_share", "book_value_per_share", "元"),
        ("price", "price", "元"),
        ("peer_pe", "peer_pe", "x"),
        ("peer_pb", "peer_pb", "x"),
        ("pe_percentile", "pe_percentile", "ratio"),
    )
    pattern_groups = (
        (_REVENUE_PATTERNS, "revenue"),
        (_PROFIT_PATTERNS, "net_profit"),
    )
    single_patterns = (
        (_EPS_PATTERNS, "eps", "元"),
        (_PRICE_PATTERNS, "price", "元"),
        (_BPS_PATTERNS, "book_value_per_share", "元"),
    )

    for item in evidence:
        text = item.content or ""
        period_hint = item.period
        metadata = dict(item.metadata or {})
        raw_subject_ticker = str(
            metadata.get("subject_ticker")
            or metadata.get("peer_ticker")
            or metadata.get("ticker")
            or ""
        )
        subject_ticker = raw_subject_ticker.zfill(6) if raw_subject_ticker else ""
        subject_company = str(
            metadata.get("subject_company")
            or metadata.get("peer_name")
            or metadata.get("company")
            or subject_ticker
        )
        for key, metric_name, unit in structured_fields:
            if metadata.get(key) is None:
                continue
            try:
                value = float(metadata[key])
            except (TypeError, ValueError):
                continue
            out.append(
                ExtractedMetric(
                    metric_name,
                    str(period_hint) if period_hint else None,
                    value,
                    "CNY",
                    unit,
                    item.id,
                    subject_ticker,
                    subject_company,
                )
            )

        for patterns, metric_name in pattern_groups:
            for pattern in patterns:
                for match in pattern.finditer(text):
                    out.append(
                        ExtractedMetric(
                            metric_name,
                            match.groupdict().get("year") or period_hint,
                            float(match.group("val")),
                            "CNY",
                            _norm_unit(match.groupdict().get("unit")),
                            item.id,
                            subject_ticker,
                            subject_company,
                        )
                    )

        for patterns, metric_name, unit in single_patterns:
            for pattern in patterns:
                match = pattern.search(text)
                if match:
                    out.append(
                        ExtractedMetric(
                            metric_name,
                            period_hint,
                            float(match.group("val")),
                            "CNY",
                            unit,
                            item.id,
                            subject_ticker,
                            subject_company,
                        )
                    )

        for pattern, metric_name in ((_PEER_PE, "peer_pe"), (_PEER_PB, "peer_pb")):
            match = pattern.search(text)
            if match:
                out.append(
                    ExtractedMetric(
                        metric_name,
                        period_hint,
                        float(match.group("val")),
                        "CNY",
                        "x",
                        item.id,
                        subject_ticker,
                        subject_company,
                    )
                )
    return out


def series_by_metric(
    metrics: list[ExtractedMetric],
    metric: str,
    *,
    ticker: str | None = None,
    company: str | None = None,
) -> list[ExtractedMetric]:
    """按主体和期间排序去重；指定主体时绝不消费其他公司的记录。"""
    normalized_ticker = str(ticker or "").zfill(6) if ticker else None
    rows = sorted(
        (
            row
            for row in metrics
            if row.metric == metric
            and row.period
            and (normalized_ticker is None or row.ticker == normalized_ticker)
            and (company is None or row.company == company)
        ),
        key=lambda row: str(row.period),
    )
    seen: set[tuple[str, str, str]] = set()
    unique: list[ExtractedMetric] = []
    for row in rows:
        period = str(row.period)
        key = (row.ticker, row.company, period)
        if key not in seen:
            seen.add(key)
            unique.append(row)
    return unique


def group_metrics_by_subject(
    metrics: Iterable[ExtractedMetric],
) -> dict[tuple[str, str], list[ExtractedMetric]]:
    """按 ticker/company 严格分组，缺少主体标识的数据独立成组。"""
    grouped: dict[tuple[str, str], list[ExtractedMetric]] = {}
    for row in metrics:
        key = (row.ticker, row.company)
        grouped.setdefault(key, []).append(row)
    return grouped


def build_peer_comparison_matrix(
    metrics: list[ExtractedMetric],
    *,
    topic: str = "peer_comparison",
) -> PeerComparisonMatrix | None:
    """只输出至少两个主体共有的指标与期间，确保矩阵口径一致。"""
    grouped = {
        key: rows
        for key, rows in group_metrics_by_subject(metrics).items()
        if key[0] or key[1]
    }
    if len(grouped) < 2:
        return None
    common_metrics = set.intersection(
        *({row.metric for row in rows} for rows in grouped.values())
    )
    matrix_rows: list[PeerMetricRow] = []
    for metric in sorted(common_metrics):
        periods_by_subject = [
            {str(row.period) for row in rows if row.metric == metric and row.period}
            for rows in grouped.values()
        ]
        common_periods = set.intersection(*periods_by_subject) if periods_by_subject else set()
        for (ticker, company), rows in sorted(grouped.items()):
            for period in sorted(common_periods):
                row = next(
                    item
                    for item in rows
                    if item.metric == metric and str(item.period) == period
                )
                matrix_rows.append(
                    PeerMetricRow(
                        ticker=ticker,
                        company=company,
                        metric=metric,
                        period=period,
                        value=row.value,
                        unit=row.unit,
                        currency=row.currency,
                        evidence_ids=[row.source_evidence_id],
                    )
                )
    if not matrix_rows:
        return None
    evidence_ids = sorted(
        {evidence_id for row in matrix_rows for evidence_id in row.evidence_ids}
    )
    return PeerComparisonMatrix(
        id=f"peer_matrix_{uuid4().hex[:10]}",
        topic=topic,
        rows=matrix_rows,
        tickers=sorted({row.ticker for row in matrix_rows}),
        metrics=sorted({row.metric for row in matrix_rows}),
        period_basis=sorted({str(row.period) for row in matrix_rows if row.period}),
        evidence_ids=evidence_ids,
        metadata={"lineage_kind": "evidence_calculation_ids", "basis": "common_periods"},
    )


def latest_metric(
    metrics: list[ExtractedMetric], metric: str
) -> ExtractedMetric | None:
    rows = [row for row in metrics if row.metric == metric]
    if not rows:
        return None
    rows.sort(key=lambda row: str(row.period or ""), reverse=True)
    return rows[0]
