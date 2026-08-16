"""Research Workspace HTTP 冒烟（不强制外网）。"""

from __future__ import annotations

from fastapi.testclient import TestClient

from research_api.server import app


def test_health() -> None:
    client = TestClient(app)
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json()["ok"] is True


def test_start_research_returns_id() -> None:
    client = TestClient(app)
    res = client.post("/api/research", json={"query": "分析贵州茅台未来投资价值"})
    assert res.status_code == 200
    body = res.json()
    assert body.get("research_id")
    assert body.get("status") in {"queued", "running"}
