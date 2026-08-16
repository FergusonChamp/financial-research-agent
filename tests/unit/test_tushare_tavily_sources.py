"""Tushare / Tavily 兜底与估值 Evidence 钉住。"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from financial_agent.evidence.fact_table import FactTable
from financial_agent.evidence.schemas import Evidence
from financial_agent.providers.keys import resolve_tavily_api_key, resolve_tushare_token
from financial_agent.providers.tavily.search_provider import TavilySearchProvider
from financial_agent.providers.tushare.client import TushareClient, to_ts_code
from financial_agent.retrieval.ashare_runtime import (
    AshareRuntimeBackend,
    _is_pinned_valuation_evidence,
    _needs_tavily_qual_fallback,
)


def test_to_ts_code_exchanges():
    assert to_ts_code("600519") == "600519.SH"
    assert to_ts_code("000001") == "000001.SZ"
    assert to_ts_code("300750") == "300750.SZ"
    assert to_ts_code("430047") == "430047.BJ"
    assert to_ts_code("830799") == "830799.BJ"
    assert to_ts_code("600519.SH") == "600519.SH"


def test_resolve_keys_empty_without_env(monkeypatch):
    monkeypatch.delenv("TUSHARE_TOKEN", raising=False)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setattr(
        "financial_agent.providers.keys._windows_user_env", lambda _name: ""
    )
    assert resolve_tushare_token() == ""
    assert resolve_tavily_api_key() == ""


def test_resolve_keys_accepts_explicit():
    assert resolve_tushare_token("abc") == "abc"
    assert resolve_tavily_api_key("xyz") == "xyz"


def test_tushare_no_token_does_not_raise(monkeypatch):
    monkeypatch.delenv("TUSHARE_TOKEN", raising=False)
    monkeypatch.setattr(
        "financial_agent.providers.keys._windows_user_env", lambda _name: ""
    )
    client = TushareClient(token="")
    price, as_of, warnings = client.fetch_latest_close("600519")
    assert price is None and as_of is None
    assert any("missing_token" in w for w in warnings)
    basic, warn2 = client.fetch_daily_basic("600519")
    assert basic is None
    assert any("missing_token" in w for w in warn2)


def test_tavily_no_key_does_not_raise(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setattr(
        "financial_agent.providers.keys._windows_user_env", lambda _name: ""
    )
    prov = TavilySearchProvider(api_key="")
    ev, warnings = prov.search_to_evidence(
        "moutai risk", company="Moutai", ticker="600519"
    )
    assert ev == []
    assert any("missing_api_key" in w for w in warnings)


def test_mock_tushare_close_and_fact_table(monkeypatch):
    monkeypatch.setenv("TUSHARE_TOKEN", "fake-token")
    client = TushareClient()
    fake_frame = MagicMock()
    fake_frame.empty = False
    fake_frame.columns = ["trade_date", "close"]
    fake_frame.sort_values.return_value = fake_frame
    row = {"close": 1680.0, "trade_date": "20260801"}
    fake_frame.iloc = MagicMock()
    fake_frame.iloc.__getitem__ = MagicMock(return_value=row)

    with patch.object(client, "_api", return_value=MagicMock(daily=MagicMock(return_value=fake_frame))):
        price, as_of, warnings = client.fetch_latest_close("600519")
    assert price == 1680.0
    assert as_of == "2026-08-01"

    table = FactTable()
    ev = Evidence(
        id="mkt1",
        source="tushare://daily",
        document="市场快照",
        content="股价：1680",
        metadata={
            "ticker": "600519",
            "company": "贵州茅台",
            "provider": "tushare",
            "document_type": "announcement",
            "price": 1680.0,
            "pe": 25.0,
            "pb": 8.0,
            "period": "2026",
        },
        score=0.95,
    )
    table.ingest_evidence([ev])
    facts = {f.metric: f.value for f in table.list_facts()}
    assert facts.get("price") == 1680.0 or any(
        getattr(f, "metric", "") == "price" for f in table.list_facts()
    )
    # 至少能收录 tushare provider 的数值事实
    assert len(table) >= 1


def test_mock_tavily_to_evidence_and_fact_table(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "fake-key")
    prov = TavilySearchProvider()
    fake_resp = MagicMock()
    fake_resp.raise_for_status = MagicMock()
    fake_resp.json.return_value = {
        "results": [
            {
                "title": "茅台风险提示",
                "content": "面临渠道与消费降级风险",
                "url": "https://example.com/risk",
                "score": 0.8,
            }
        ]
    }
    with patch("financial_agent.providers.tavily.search_provider.httpx.Client") as client_cls:
        client_cls.return_value.__enter__.return_value.post.return_value = fake_resp
        ev, warnings = prov.search_to_evidence(
            "贵州茅台 600519 风险提示",
            company="贵州茅台",
            ticker="600519",
            topic="risk",
        )
    assert len(ev) == 1
    assert ev[0].metadata["provider"] == "tavily"
    assert "渠道" in ev[0].content
    assert warnings == []

    table = FactTable()
    # research 文本未必进数值事实，但 ingest 不应抛
    table.ingest_evidence(ev)


def test_needs_tavily_when_disclosure_thin():
    assert _needs_tavily_qual_fallback([], topic="risk") is True
    title_only = [
        Evidence(
            id="d1",
            source="cninfo://x",
            document="annual",
            content="Moutai 2023 annual report summary from cninfo portal.",
            metadata={"provider": "cninfo", "document_type": "annual_report"},
        )
    ]
    assert _needs_tavily_qual_fallback(title_only, topic="risk") is True
    rich_body = (
        "\u516c\u53f8\u9762\u4e34\u7684\u4e3b\u8981\u98ce\u9669\u5305\u62ec\u6e20\u9053"
        "\u5e93\u5b58\u4e0e\u76d1\u7ba1\u5408\u89c4\u98ce\u9669\uff0c\u4ee5\u53ca\u884c"
        "\u4e1a\u653f\u7b56\u53d8\u5316\u5e26\u6765\u7684\u4e0d\u786e\u5b9a\u6027\u3002"
    ) * 3
    rich = [
        Evidence(
            id="d2",
            source="cninfo://x",
            document="risk",
            content=rich_body,
            metadata={"provider": "cninfo", "document_type": "annual_report"},
        )
    ]
    assert _needs_tavily_qual_fallback(rich, topic="risk") is False


def test_is_pinned_valuation_evidence():
    assert _is_pinned_valuation_evidence(
        Evidence(
            id="a",
            source="x",
            document="d",
            content="c",
            metadata={"price": 10.0},
        )
    )
    assert _is_pinned_valuation_evidence(
        Evidence(
            id="b",
            source="x",
            document="d",
            content="c",
            metadata={"document_type": "announcement", "pe": 12.0},
        )
    )
    assert not _is_pinned_valuation_evidence(
        Evidence(
            id="c",
            source="x",
            document="d",
            content="标题",
            metadata={"document_type": "research", "provider": "tavily"},
        )
    )


@pytest.mark.asyncio
async def test_retrieve_pins_price_evidence_before_topk():
    """大量普通证据时，带 price 的市场快照仍应保留。"""

    class FakeFin:
        def build_evidence_pack(self, **kwargs):
            items = []
            for i in range(40):
                items.append(
                    Evidence(
                        id=f"ann_{i}",
                        source="akshare://ths",
                        document=f"年报{i}",
                        content=f"营收占位 {i}",
                        metadata={
                            "provider": "akshare",
                            "document_type": "annual_report",
                            "ticker": "600519",
                            "revenue": 100.0 + i,
                        },
                        score=0.9,
                    )
                )
            items.append(
                Evidence(
                    id="mkt_pin",
                    source="tushare://daily_basic",
                    document="市场估值快照",
                    content="股价：100",
                    metadata={
                        "provider": "tushare",
                        "document_type": "announcement",
                        "ticker": "600519",
                        "price": 100.0,
                        "pe": 20.0,
                    },
                    score=0.5,
                )
            )
            return items

    class FakeDisc:
        def to_evidence(self, **kwargs):
            return []

    backend = AshareRuntimeBackend(financial=FakeFin(), disclosure=FakeDisc())
    hits = await backend.retrieve(
        ["估值 PE"],
        top_k=5,
        filters={"ticker": "600519", "company": "贵州茅台", "topic": "valuation"},
    )
    ids = [h["chunk_id"] for h in hits]
    assert "mkt_pin" in ids
    assert any((h.get("metadata") or {}).get("price") is not None for h in hits)
