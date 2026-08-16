"""Peer matrix / 动态同行 / 多主体不混算。"""

from __future__ import annotations

import pytest
from agent_base.agent_core.context import RunContext

from financial_agent.analysis.financial_executor import FinancialExecutor
from financial_agent.analysis.financial_extractor import (
    build_peer_comparison_matrix,
    extract_metrics_from_evidence,
)
from financial_agent.evidence.schemas import Evidence, ResearchTask, TaskType
from financial_agent.providers.ashare.competition import (
    build_competition_evidence,
    build_peer_financial_pack,
)
from financial_agent.providers.ashare.peers import PeerCandidate, discover_peers
from financial_agent.tools import build_tool_registry
from agent_base.tools.executor import ToolExecutor


def test_discover_peers_static_and_injected():
    static = discover_peers("600519", limit=5)
    assert any(p.ticker == "000858" for p in static)

    def fake_discovery(ticker, *, industry=None, limit=5):
        return [
            PeerCandidate(
                ticker="000596",
                name="古井贡酒",
                source="injected",
                reason="industry_fixture",
            )
        ]

    mixed = discover_peers("600519", limit=5, discovery=fake_discovery)
    assert any(p.ticker == "000858" and p.source == "static" for p in mixed)
    assert any(p.ticker == "000596" and p.source == "injected" for p in mixed)


def test_discover_peers_unknown_without_discovery_returns_empty():
    assert discover_peers("999999", limit=3) == []


def test_competition_pack_has_lineage_fields():
    pack = build_peer_financial_pack(
        ticker="600519",
        company="贵州茅台",
        peer_rows=[
            {
                "ticker": "000858",
                "name": "五粮液",
                "period": "2024",
                "revenue": 800,
                "net_profit": 300,
                "evidence_id": "ev_wly_2024",
            }
        ],
        peers=[
            PeerCandidate("000858", "五粮液", source="static", reason="PEER_UNIVERSE")
        ],
    )
    assert pack.rows
    assert pack.evidence_ids == ["ev_wly_2024"]
    assert pack.metadata["subject_ticker"] == "600519"


def test_competition_evidence_includes_matrix_and_subject_tickers():
    evs = build_competition_evidence(
        ticker="600519",
        company="贵州茅台",
        peer_rows=[
            {
                "ticker": "000858",
                "name": "五粮液",
                "period": "2024",
                "revenue": 800,
                "net_profit": 300,
            }
        ],
    )
    assert any((e.metadata or {}).get("peer_matrix") for e in evs)
    peer_ev = next(e for e in evs if (e.metadata or {}).get("peer_ticker") == "000858")
    assert peer_ev.metadata.get("subject_ticker") == "000858"


@pytest.mark.asyncio
async def test_financial_executor_does_not_mix_tickers():
    evidence = [
        Evidence(
            id="ev_mt_22",
            source="akshare://x",
            document="茅台2022",
            period="2022",
            content="2022年营业总收入100亿元",
            metadata={
                "company": "贵州茅台",
                "ticker": "600519",
                "subject_ticker": "600519",
                "subject_company": "贵州茅台",
                "revenue": 100,
                "net_profit": 50,
                "provider": "akshare",
                "document_type": "annual_report",
            },
        ),
        Evidence(
            id="ev_mt_23",
            source="akshare://x",
            document="茅台2023",
            period="2023",
            content="2023年营业总收入120亿元",
            metadata={
                "company": "贵州茅台",
                "ticker": "600519",
                "subject_ticker": "600519",
                "subject_company": "贵州茅台",
                "revenue": 120,
                "net_profit": 60,
                "provider": "akshare",
                "document_type": "annual_report",
            },
        ),
        Evidence(
            id="ev_wly_22",
            source="akshare://x",
            document="五粮液2022",
            period="2022",
            content="2022年营业总收入80亿元",
            metadata={
                "company": "五粮液",
                "ticker": "000858",
                "subject_ticker": "000858",
                "subject_company": "五粮液",
                "revenue": 80,
                "net_profit": 30,
                "provider": "akshare",
                "document_type": "annual_report",
            },
        ),
        Evidence(
            id="ev_wly_23",
            source="akshare://x",
            document="五粮液2023",
            period="2023",
            content="2023年营业总收入90亿元",
            metadata={
                "company": "五粮液",
                "ticker": "000858",
                "subject_ticker": "000858",
                "subject_company": "五粮液",
                "revenue": 90,
                "net_profit": 35,
                "provider": "akshare",
                "document_type": "annual_report",
            },
        ),
    ]
    extracted = extract_metrics_from_evidence(evidence)
    matrix = build_peer_comparison_matrix(extracted)
    assert matrix is not None
    assert set(matrix.tickers) == {"600519", "000858"}
    assert "revenue" in matrix.metrics

    registry = build_tool_registry()
    executor = FinancialExecutor(ToolExecutor(registry))
    result = await executor.execute(
        ResearchTask(
            id="financial_metrics",
            type=TaskType.CALCULATION,
            goal="比较盈利与增长",
            metrics=["revenue_growth", "cagr", "net_margin"],
        ),
        ctx=RunContext(tenant_id="t", user_id="u", session_id="s", trace_id="tr"),
        entity="贵州茅台",
        ticker="600519",
        evidence=evidence,
    )
    assert result.success
    tickers = {
        str((c.metadata or {}).get("ticker") or "")
        for c in result.calculations
    }
    assert "600519" in tickers
    assert "000858" in tickers
    # 茅台增长应为 20%，五粮液 12.5%；不可混成单一序列
    growth = {
        str((c.metadata or {}).get("ticker")): c.value
        for c in result.calculations
        if c.metric == "revenue_growth"
    }
    assert abs(growth["600519"] - 0.2) < 1e-6
    assert abs(growth["000858"] - 0.125) < 1e-6
    assert result.peer_matrices
    assert result.peer_matrices[0].calculation_ids
