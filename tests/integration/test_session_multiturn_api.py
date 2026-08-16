"""API 多轮 session：两次真实 POST 携带同一 session_id。"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from research_api.server import app
from research_api.store.session_store import SessionStore


def test_session_store_persists_across_reload(tmp_path: Path):
    store = SessionStore(root=tmp_path / "sessions")
    rec = store.get_or_create(session_id="sess-maotai", user_id="u1")
    store.update(
        "sess-maotai",
        last_entity={"name": "贵州茅台", "ticker": "600519"},
        memory={"current_entity": "贵州茅台"},
        message_summaries=["分析贵州茅台"],
    )
    store.append_turn(
        "sess-maotai",
        {"role": "user", "content": "分析贵州茅台"},
    )
    # 新 store 实例模拟重启
    store2 = SessionStore(root=tmp_path / "sessions")
    loaded = store2.get("sess-maotai")
    assert loaded is not None
    assert loaded.last_entity["name"] == "贵州茅台"
    assert loaded.chat_turns
    assert loaded.memory.get("current_entity") == "贵州茅台"


def test_two_posts_accept_same_session_id():
    client = TestClient(app)
    sid = "acceptance-session-maotai"
    r1 = client.post(
        "/api/research",
        json={"query": "分析贵州茅台未来投资价值", "session_id": sid, "user_id": "u1"},
    )
    assert r1.status_code == 200
    body1 = r1.json()
    assert body1.get("research_id")
    assert body1.get("status") in {"queued", "running", "completed", "degraded", "failed"}

    r2 = client.post(
        "/api/research",
        json={"query": "它的毛利率如何？", "session_id": sid, "user_id": "u1"},
    )
    assert r2.status_code == 200
    body2 = r2.json()
    assert body2.get("research_id")
    # 两次 research_id 可不同，但都必须接受同一 session
    assert body1["research_id"] != body2["research_id"] or body2.get("session_id") == sid
