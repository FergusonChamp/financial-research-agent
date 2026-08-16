"""rag_app 单元测试（mock Qdrant / graph）。"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from rag_app.api.server import app
from rag_app.chat_service import stream_chat
from rag_app.config import (
    DEFAULT_CHUNK_COLLECTIONS,
    AppState,
    get_app_state,
    reset_app_state_for_tests,
    resolve_collection_for_strategy,
)
from rag_app.evaluation_service import load_evaluation_summary
from rag_app.session_service import apply_session_payload
from rag_app.status_service import build_status_payload
from rag_app.websocket import events as ev


@pytest.fixture(autouse=True)
def _reset_state() -> None:
    reset_app_state_for_tests()


def test_default_chunk_collection_mapping() -> None:
    assert DEFAULT_CHUNK_COLLECTIONS["recursive"] == "rag_exp_recursive_s800_o100"
    assert DEFAULT_CHUNK_COLLECTIONS["semantic"] == "rag_exp_semantic_t0p8_lim800"
    assert DEFAULT_CHUNK_COLLECTIONS["parent_child"] == "rag_exp_parent_child_p2000_c500"


def test_resolve_recursive_falls_back_to_daily_collection() -> None:
    names = {"langgraph_rag_chunks"}
    coll, ready = resolve_collection_for_strategy(
        "recursive", names, fallback="langgraph_rag_chunks"
    )
    assert ready is True
    assert coll == "langgraph_rag_chunks"
    # semantic / parent_child 不回退
    _, ready_s = resolve_collection_for_strategy(
        "semantic", names, fallback="langgraph_rag_chunks"
    )
    assert ready_s is False


def test_app_state_active_collection_by_chunk() -> None:
    state = reset_app_state_for_tests()
    state._known_collections = set(DEFAULT_CHUNK_COLLECTIONS.values())
    assert state.active_collection == DEFAULT_CHUNK_COLLECTIONS["recursive"]
    cfg = state.build_rag_config()
    assert cfg.qdrant_collection == DEFAULT_CHUNK_COLLECTIONS["recursive"]

    state.apply_session_updates({"chunk_strategy": "parent_child"})
    assert state.active_collection == DEFAULT_CHUNK_COLLECTIONS["parent_child"]
    assert state.build_rag_config().expand_parent_context is True


def test_app_state_recursive_fallback_when_only_daily_kb(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QDRANT_COLLECTION", "langgraph_rag_chunks")
    state = reset_app_state_for_tests()
    state.ensure_default_collection(names={"langgraph_rag_chunks"})
    assert state.chunk_strategy == "recursive"
    assert state.active_collection == "langgraph_rag_chunks"
    assert state.build_rag_config().qdrant_collection == "langgraph_rag_chunks"


def test_app_state_build_rag_config_overrides() -> None:
    state = reset_app_state_for_tests()
    state._known_collections = {DEFAULT_CHUNK_COLLECTIONS["parent_child"]}
    state.chunk_strategy = "parent_child"
    state.top_k = 7
    state.retrieval_strategy = "dense"
    cfg = state.build_rag_config()
    assert cfg.qdrant_collection == DEFAULT_CHUNK_COLLECTIONS["parent_child"]
    assert cfg.top_k == 7
    assert cfg.expand_parent_context is True
    assert cfg.trace_enabled is True


def test_session_accepts_hybrid_retrieval() -> None:
    state = get_app_state()
    state.apply_session_updates({"retrieval_strategy": "hybrid"})
    assert state.retrieval_strategy == "hybrid"
    with pytest.raises(ValueError, match="retrieval_strategy"):
        state.apply_session_updates({"retrieval_strategy": "not_a_strategy"})


def test_event_helpers_include_labels() -> None:
    start = ev.node_start("retrieval")
    assert start["type"] == "node_start"
    assert start["label"] == "Retrieval"
    end = ev.node_end("context", 12.3)
    assert end["label"] == "Context Assembly"
    assert end["duration"] == 12
    done = ev.done_event(conversation_id="c1", trace_id="t-abc")
    assert done["type"] == "done"
    assert done["conversation_id"] == "c1"
    assert done["trace_id"] == "t-abc"

def _mock_client_with_collections(*names: str) -> MagicMock:
    client = MagicMock()
    cols = MagicMock()
    items = []
    for name in names:
        item = MagicMock()
        item.name = name
        items.append(item)
    cols.collections = items
    client.get_collections.return_value = cols
    client.count.return_value = MagicMock(count=42)
    return client


def test_status_payload_ready_with_exp_collections() -> None:
    state = reset_app_state_for_tests()
    coll = DEFAULT_CHUNK_COLLECTIONS["recursive"]
    client = _mock_client_with_collections(coll)
    payload = build_status_payload(state, client=client)
    assert payload["ready"] is True
    assert payload["collection"] == coll
    assert payload["active_collection"] == coll
    assert payload["source"] == "default"
    assert "upload_collection" not in payload
    ids = {row["id"] for row in payload["available_chunk_strategies"]}
    assert ids == {"recursive", "semantic", "parent_child"}
    recursive = next(
        r for r in payload["available_chunk_strategies"] if r["id"] == "recursive"
    )
    assert recursive["ready"] is True


def test_status_payload_ready_via_daily_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QDRANT_COLLECTION", "langgraph_rag_chunks")
    state = reset_app_state_for_tests()
    client = _mock_client_with_collections("langgraph_rag_chunks")
    payload = build_status_payload(state, client=client)
    assert payload["ready"] is True
    assert payload["active_collection"] == "langgraph_rag_chunks"
    recursive = next(
        r for r in payload["available_chunk_strategies"] if r["id"] == "recursive"
    )
    assert recursive["ready"] is True
    assert recursive["fallback"] is True
    semantic = next(
        r for r in payload["available_chunk_strategies"] if r["id"] == "semantic"
    )
    assert semantic["ready"] is False


def test_status_payload_missing_collection() -> None:
    state = reset_app_state_for_tests()
    client = _mock_client_with_collections()
    payload = build_status_payload(state, client=client)
    assert payload["ready"] is False
    assert "prepare_indexes" in (payload["message"] or "") or "not found" in (
        payload["message"] or ""
    )
    assert all(not row["ready"] for row in payload["available_chunk_strategies"])


def test_apply_session_payload_updates_status() -> None:
    state = reset_app_state_for_tests()
    coll = DEFAULT_CHUNK_COLLECTIONS["parent_child"]
    client = _mock_client_with_collections(coll)
    apply_session_payload({"chunk_strategy": "parent_child"}, state=state)
    payload = build_status_payload(state, client=client)
    assert payload["chunk_strategy"] == "parent_child"
    assert payload["active_collection"] == coll


@pytest.mark.asyncio
async def test_stream_chat_without_prior_upload() -> None:
    state = AppState(top_k=5)
    state._known_collections = {DEFAULT_CHUNK_COLLECTIONS["recursive"]}

    class ChunkObj:
        content = "body text"
        score = 0.91
        metadata = {"source_path": "doc.md"}

    class FakeGraph:
        async def astream(self, *_a: Any, **_k: Any):
            yield {"router": {"need_rag": True}}
            yield {"retrieval": {"retrieved_chunks": [ChunkObj()]}}
            yield {"generation": {"answer": "LangGraph is …"}}

        async def ainvoke(self, *_a: Any, **_k: Any):
            return {"answer": "LangGraph is …"}

    runner = MagicMock()
    runner._graph = FakeGraph()
    runner._collector = None
    runner._storage = None
    events = [
        e async for e in stream_chat("What is LangGraph?", state=state, runner=runner)
    ]
    types = [e["type"] for e in events]
    assert "error" not in types
    assert "retrieval" in types
    assert "generation" in types
    assert types[-1] == "done"


@pytest.mark.asyncio
async def test_stream_chat_applies_chunk_override() -> None:
    state = AppState()
    state._known_collections = set(DEFAULT_CHUNK_COLLECTIONS.values())
    created: dict[str, Any] = {}

    class FakeGraph:
        async def astream(self, *_a: Any, **_k: Any):
            yield {"generation": {"answer": "ok"}}

        async def ainvoke(self, *_a: Any, **_k: Any):
            return {"answer": "ok"}

    def fake_create(cfg: Any, **_kwargs: Any) -> MagicMock:
        created["collection"] = cfg.qdrant_collection
        created["strategy"] = cfg.retrieval_strategy
        runner = MagicMock()
        runner._graph = FakeGraph()
        runner._collector = None
        runner._storage = None
        return runner

    with patch("rag_app.chat_service.create_rag_runner", side_effect=fake_create):
        events = [
            e
            async for e in stream_chat(
                "hi",
                state=state,
                overrides={"chunk_strategy": "semantic"},
            )
        ]
    assert "error" not in [e["type"] for e in events]
    assert created["collection"] == DEFAULT_CHUNK_COLLECTIONS["semantic"]
    assert state.chunk_strategy == "semantic"


@pytest.mark.asyncio
async def test_stream_chat_starts_trace_when_collector_present() -> None:
    from agent_base.tracing import TraceCollector

    state = AppState(top_k=5)
    state._known_collections = {DEFAULT_CHUNK_COLLECTIONS["recursive"]}
    collector = TraceCollector()

    class FakeGraph:
        async def astream(self, *_a: Any, **_k: Any):
            collector.start_span("router")
            collector.end_span(status="ok")
            yield {"router": {"need_rag": True}}
            collector.start_span("generation")
            collector.end_span(status="ok")
            yield {"generation": {"answer": "ok"}}

        async def ainvoke(self, *_a: Any, **_k: Any):
            return {"answer": "ok"}

    runner = MagicMock()
    runner._graph = FakeGraph()
    runner._collector = collector
    runner._storage = None
    events = [e async for e in stream_chat("hi", state=state, runner=runner)]
    types = [e["type"] for e in events]
    assert "error" not in types
    assert types[-1] == "done"
    assert runner.last_trace is not None
    assert runner.last_trace.status == "ok"


def test_api_session_endpoint() -> None:
    reset_app_state_for_tests()
    coll = DEFAULT_CHUNK_COLLECTIONS["semantic"]
    with patch(
        "rag_app.session_service.build_status_payload",
        return_value={
            "ready": True,
            "chunk_strategy": "semantic",
            "active_collection": coll,
            "retrieval_strategy": "dense",
        },
    ):
        client = TestClient(app)
        res = client.post(
            "/api/session",
            json={"chunk_strategy": "semantic", "top_k": 8},
        )
    assert res.status_code == 200
    assert res.json()["chunk_strategy"] == "semantic"

    ok_hybrid = TestClient(app).post(
        "/api/session", json={"retrieval_strategy": "hybrid"}
    )
    assert ok_hybrid.status_code == 200
    assert ok_hybrid.json()["retrieval_strategy"] == "hybrid"


def test_api_status_and_pages() -> None:
    with patch(
        "rag_app.api.server.build_status_payload",
        return_value={
            "ready": True,
            "collection": DEFAULT_CHUNK_COLLECTIONS["recursive"],
            "active_collection": DEFAULT_CHUNK_COLLECTIONS["recursive"],
            "documents": None,
            "chunks": 10,
            "source": "default",
            "available_chunk_strategies": [],
        },
    ):
        client = TestClient(app)
        res = client.get("/api/status")
        assert res.status_code == 200
        assert res.json()["ready"] is True
        assert client.get("/").status_code == 200
        assert client.get("/evaluation").status_code == 200
        assert client.get("/knowledge").status_code == 200
        assert client.get("/traces").status_code == 200


def test_api_evaluation_reads_results(tmp_path) -> None:
    latest = {
        "experiments": [
            {
                "experiment_id": "stage_a_recursive",
                "label": "recursive k5",
                "config": {"chunk_strategy": "recursive", "top_k": 5},
                "metrics": {
                    "recall": 1.0,
                    "mrr": 0.6,
                    "precision": 0.5,
                    "latency": 3000,
                },
            }
        ]
    }
    (tmp_path / "latest.json").write_text(
        __import__("json").dumps(latest), encoding="utf-8"
    )
    summary = load_evaluation_summary(tmp_path)
    assert summary["available"] is True
    assert summary["experiments"][0]["recall"] == 1.0

    empty = load_evaluation_summary(tmp_path / "missing")
    assert empty["available"] is False


def test_api_evaluation_endpoint() -> None:
    with patch(
        "rag_app.api.server.load_evaluation_summary",
        return_value={"available": False, "experiments": [], "hint": "run bench"},
    ):
        client = TestClient(app)
        res = client.get("/api/evaluation")
        assert res.json()["available"] is False
