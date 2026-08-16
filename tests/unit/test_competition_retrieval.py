"""竞争检索与 metadata filter 测试。"""

from __future__ import annotations

import pytest

from financial_agent.evidence.schemas import Evidence
from financial_agent.providers.ashare.competition import build_competition_evidence
from financial_agent.retrieval.ashare_runtime import (
    AshareRuntimeBackend,
    _apply_metadata_filters,
    _rank_evidence,
)


def test_build_competition_evidence_includes_peer_universe():
    evs = build_competition_evidence(
        ticker="300750",
        company="宁德时代",
        industry="电池",
        peer_rows=[
            {
                "ticker": "002594",
                "name": "比亚迪",
                "period": "2024",
                "revenue": 1000,
                "net_profit": 50,
            }
        ],
    )
    assert evs
    assert any((e.metadata or {}).get("topic") == "competition" for e in evs)
    assert any("同行" in e.content or "对照" in e.content for e in evs)


def test_rank_prefers_competition_when_requested():
    competition = Evidence(
        id="c1",
        source="ashare://peer_universe",
        document="竞争对照",
        content="竞争格局 同行 市占率对照",
        metadata={"topic": "competition", "provider": "peer_universe"},
        score=0.5,
    )
    annual = Evidence(
        id="a1",
        source="akshare://abstract",
        document="财务摘要",
        content="营业收入 100 亿元",
        metadata={"document_type": "annual_report", "provider": "akshare"},
        score=0.9,
    )
    ranked = _rank_evidence(
        [annual, competition],
        "宁德时代 竞争格局",
        prefer_competition=True,
    )
    assert ranked[0].id == "c1"


def test_metadata_filter_keeps_competition_topic():
    evs = [
        Evidence(
            id="1",
            source="x",
            document="d",
            content="c",
            metadata={"topic": "competition", "provider": "peer_universe"},
        ),
        Evidence(
            id="2",
            source="y",
            document="d2",
            content="c2",
            metadata={"provider": "other", "document_type": "news"},
        ),
    ]
    filtered = _apply_metadata_filters(evs, {"topic": "competition"})
    assert any(e.id == "1" for e in filtered)


@pytest.mark.asyncio
async def test_runtime_competition_flag():
    backend = AshareRuntimeBackend()
    assert backend._is_competition_query(
        ["竞争格局与盈利趋势"], {"ticker": "300750", "topic": "competition"}
    )
    assert not backend._is_competition_query(
        ["营收增长"], {"ticker": "300750", "topic": "financials"}
    )
