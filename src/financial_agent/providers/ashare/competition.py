"""基于可审计同行集合与财务摘要生成竞争 Evidence / 同行数据包。"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from financial_agent.evidence.schemas import Evidence, PeerComparisonMatrix, PeerMetricRow
from financial_agent.providers.ashare.peers import PeerCandidate, discover_peers


def _as_float(value: Any) -> float | None:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def build_peer_financial_pack(
    *,
    ticker: str,
    company: str,
    peer_rows: list[dict[str, Any]] | None = None,
    peers: list[PeerCandidate] | None = None,
    period_hint: str | None = None,
) -> PeerComparisonMatrix:
    """统一同行财务数据包：原始字段 + evidence lineage 占位。"""
    rows: list[PeerMetricRow] = []
    evidence_ids: list[str] = []
    metrics = ("revenue", "net_profit", "gross_margin", "roe")
    for row in peer_rows or []:
        peer_code = str(row.get("ticker") or "").zfill(6)
        peer_name = str(row.get("name") or peer_code)
        period = str(row.get("period") or period_hint or "")
        source_id = str(row.get("evidence_id") or "")
        if source_id:
            evidence_ids.append(source_id)
        for metric in metrics:
            value = _as_float(row.get(metric))
            if value is None:
                continue
            unit = "%" if metric in {"gross_margin", "roe"} else "亿元"
            rows.append(
                PeerMetricRow(
                    ticker=peer_code,
                    company=peer_name,
                    metric=metric,
                    period=period or None,
                    value=value,
                    unit=unit,
                    currency="CNY",
                    evidence_ids=[source_id] if source_id else [],
                    metadata={"pack": "competition_peer_financial"},
                )
            )
    peer_meta = [
        {"ticker": p.ticker, "name": p.name, "source": p.source, "reason": p.reason}
        for p in (peers or [])
    ]
    return PeerComparisonMatrix(
        id=f"comp_pack_{ticker}_{uuid4().hex[:8]}",
        topic="competition",
        rows=rows,
        tickers=sorted({r.ticker for r in rows} | {str(ticker).zfill(6)}),
        metrics=sorted({r.metric for r in rows}),
        period_basis=sorted({str(r.period) for r in rows if r.period}),
        evidence_ids=sorted(set(evidence_ids)),
        metadata={
            "subject_ticker": str(ticker).zfill(6),
            "subject_company": company,
            "peers": peer_meta,
            "lineage_kind": "evidence_ids",
        },
    )


def build_competition_evidence(
    *,
    ticker: str,
    company: str,
    industry: str | None = None,
    peer_rows: list[dict[str, Any]] | None = None,
    discovery: Any | None = None,
    limit: int = 5,
) -> list[Evidence]:
    """生成竞争格局证据，不编造市占率数字。"""
    peers = discover_peers(
        ticker, industry=industry, limit=limit, discovery=discovery
    )
    fetched_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    out: list[Evidence] = []
    peer_names = [p.name for p in peers] or [
        row.get("name") for row in (peer_rows or []) if row.get("name")
    ]
    universe_text = "、".join(str(name) for name in peer_names if name) or (
        "暂无静态同行表覆盖，以下使用已提供公司资料"
    )
    industry_label = industry or "相关行业"
    pack = build_peer_financial_pack(
        ticker=ticker,
        company=company,
        peer_rows=peer_rows,
        peers=peers,
    )
    out.append(
        Evidence(
            id=f"comp_universe_{ticker}_{uuid4().hex[:6]}",
            source="ashare://peer_universe",
            document=f"{company}竞争公司集合",
            period=str(datetime.now().year),
            content=(
                f"{company}（{ticker}）在{industry_label}的可审计同行对照集合为："
                f"{universe_text}。以下比较基于公开财务摘要，不提供未经证实的市占率估计。"
            ),
            metadata={
                "company": company,
                "ticker": ticker,
                "document_type": "research",
                "provider": "peer_universe",
                "topic": "competition",
                "industry": industry,
                "peers": [
                    {
                        "ticker": p.ticker,
                        "name": p.name,
                        "source": p.source,
                        "reason": p.reason,
                    }
                    for p in peers
                ],
                "peer_matrix": pack.model_dump(),
                "missing_peers": not bool(peers),
                "degradation": (
                    ["missing_peer_universe"] if not peers else []
                ),
                "fetched_at": fetched_at,
            },
            score=0.93,
        )
    )

    # 汇总矩阵证据：便于 coverage / report 直接消费
    if pack.rows:
        matrix_bits = []
        for row in pack.rows:
            if row.value is None:
                continue
            matrix_bits.append(
                f"{row.company}({row.ticker}) {row.period or ''} "
                f"{row.metric}={row.value}{row.unit}"
            )
        out.append(
            Evidence(
                id=f"comp_matrix_{ticker}_{uuid4().hex[:6]}",
                source="ashare://peer_financial_matrix",
                document=f"{company}同行财务对照矩阵",
                period=pack.period_basis[-1] if pack.period_basis else None,
                content="；".join(matrix_bits[:40]) + "；口径=可比公司样本，非行业市占率。",
                metadata={
                    "company": company,
                    "ticker": ticker,
                    "document_type": "research",
                    "provider": "peer_universe",
                    "topic": "competition",
                    "peer_matrix": pack.model_dump(),
                    "fetched_at": fetched_at,
                },
                score=0.9,
            )
        )

    for row in peer_rows or []:
        peer_code = str(row.get("ticker") or "").zfill(6)
        peer_name = str(row.get("name") or peer_code)
        period = str(row.get("period") or "")
        bits = [f"同行 {peer_name}({peer_code}) {period} 财务摘要"]
        for key, label in (
            ("revenue", "营业收入"),
            ("net_profit", "净利润"),
            ("gross_margin", "毛利率"),
            ("roe", "ROE"),
        ):
            if row.get(key) is not None:
                bits.append(f"{label}={row[key]}")
        evidence_id = f"comp_peer_{peer_code}_{uuid4().hex[:6]}"
        out.append(
            Evidence(
                id=evidence_id,
                source="akshare://peer_financial_abstract",
                document=f"{peer_name}同行财务摘要",
                period=period or None,
                content="；".join(bits) + "；用于竞争格局定性规模对照。",
                metadata={
                    "company": company,
                    "ticker": ticker,
                    "subject_ticker": peer_code,
                    "subject_company": peer_name,
                    "peer_ticker": peer_code,
                    "peer_name": peer_name,
                    "document_type": "research",
                    "provider": "akshare",
                    "topic": "competition",
                    "revenue": row.get("revenue"),
                    "net_profit": row.get("net_profit"),
                    "gross_margin": row.get("gross_margin"),
                    "roe": row.get("roe"),
                    "fetched_at": fetched_at,
                },
                score=0.88,
            )
        )
    return out
