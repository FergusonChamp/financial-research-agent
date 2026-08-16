"""debug endpoint 集成合同。"""

from __future__ import annotations

from fastapi.testclient import TestClient

from research_api.server import app
from research_api.store.run_store import get_run_store


def test_debug_endpoint_shape():
    client = TestClient(app)
    store = get_run_store()
    rec = store.create("分析宁德时代(300750)未来投资价值")
    store.update_sync(
        rec.research_id,
        status="completed",
        state={
            "trace_id": "dbg-1",
            "run_status": "completed",
            "entity": {"name": "宁德时代", "ticker": "300750"},
            "evidence_ledger": [
                {
                    "id": "e1",
                    "source": "akshare://x",
                    "metadata": {
                        "provider": "akshare",
                        "url": "https://example.com",
                        "ticker": "300750",
                    },
                }
            ],
            "calculations": [{"id": "c1"}],
            "metadata": {
                "llm_calls": [
                    {
                        "model": "qwen-plus",
                        "node": "generate_report",
                        "latency_ms": 800,
                        "token_usage": {"total_tokens": 42},
                    }
                ],
                "demo_path": False,
            },
        },
        snapshot={"status": "completed"},
        trace_id="dbg-1",
    )
    res = client.get(f"/api/research/{rec.research_id}/debug")
    assert res.status_code == 200
    body = res.json()
    assert body["demo_path"] is False
    assert body["evidence_count"] == 1
    assert body["calculations_count"] == 1
    assert body["llm_calls"]
    assert "data_sources" in body
