"""agent_base.tracing 与 RAGRunner tracing 接入单元测试（无网络）。"""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent_base.tracing import (
    JsonFileTraceStorage,
    SpanRecord,
    TraceCollector,
    TraceRecord,
)
from langgraph_rag.agent.tracing_wrap import summarize_chunks, wrap_node
from langgraph_rag.runtime.rag_runner import RAGRunner


def test_trace_record_create() -> None:
    trace = TraceRecord(query="hello")
    assert trace.query == "hello"
    assert trace.status == "started"
    assert trace.trace_id
    assert isinstance(trace.spans, list)


def test_span_duration_via_context_manager() -> None:
    col = TraceCollector()
    col.start_trace("q")
    with col.span("work") as span:
        time.sleep(0.01)
        span.output = {"ok": True}
    assert len(col.current_trace.spans) == 1
    finished = col.current_trace.spans[0]
    assert finished.duration_ms is not None
    assert finished.duration_ms >= 5
    assert finished.output == {"ok": True}
    assert finished.status == "ok"
    col.end_trace()


def test_collector_api_and_nested_spans() -> None:
    col = TraceCollector()
    col.start_trace("q", metadata={"k": 1})
    col.start_span("outer", input={"a": 1})
    col.start_span("inner")
    col.end_span(output={"b": 2})
    col.end_span(output={"c": 3})
    col.record_event("ping", data={"x": 1})
    trace = col.end_trace(status="ok")
    assert trace.status == "ok"
    assert len(trace.spans) == 3
    assert trace.spans[1].parent_id == trace.spans[0].span_id


def test_json_file_storage(tmp_path: Path) -> None:
    storage = JsonFileTraceStorage(tmp_path)
    trace = TraceRecord(query="q1", status="ok")
    trace.spans.append(
        SpanRecord(name="retrieval", output={"retrieved_chunks": []}, status="ok")
    )
    path = storage.save(trace)
    assert path.exists()
    assert path.name == f"trace_{trace.trace_id}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["query"] == "q1"
    assert data["spans"][0]["name"] == "retrieval"


@pytest.mark.asyncio
async def test_rag_runner_writes_trace_file(tmp_path: Path) -> None:
    graph = MagicMock()
    graph.ainvoke = AsyncMock(return_value={"answer": "ans"})
    collector = TraceCollector()
    storage = JsonFileTraceStorage(tmp_path)
    runner = RAGRunner(graph, collector=collector, storage=storage)

    answer = await runner.run("What is LangGraph?")
    assert answer == "ans"
    assert runner.last_trace is not None
    assert runner.last_trace.query == "What is LangGraph?"
    assert runner.last_trace.status == "ok"
    files = list(tmp_path.glob("trace_*.json"))
    assert len(files) == 1
    payload = json.loads(files[0].read_text(encoding="utf-8"))
    assert payload["query"] == "What is LangGraph?"


@pytest.mark.asyncio
async def test_rag_runner_saves_trace_on_error(tmp_path: Path) -> None:
    graph = MagicMock()
    graph.ainvoke = AsyncMock(side_effect=RuntimeError("boom"))
    collector = TraceCollector()
    storage = JsonFileTraceStorage(tmp_path)
    runner = RAGRunner(graph, collector=collector, storage=storage)

    with pytest.raises(RuntimeError, match="boom"):
        await runner.run("q")
    assert runner.last_trace is not None
    assert runner.last_trace.status == "error"
    assert list(tmp_path.glob("trace_*.json"))


@pytest.mark.asyncio
async def test_retrieval_span_contains_chunk_metadata() -> None:
    collector = TraceCollector()
    collector.start_trace("q")

    async def retrieval_node(state):
        return {
            "retrieved_chunks": [
                SimpleNamespace(
                    chunk_id="c1",
                    score=0.88,
                    metadata={"source_path": "concepts/a.md"},
                )
            ]
        }

    wrapped = wrap_node("retrieval", retrieval_node, collector)
    out = await wrapped({"query": "q", "rewritten_queries": ["q"]})
    collector.end_trace()

    assert out["retrieved_chunks"][0].chunk_id == "c1"
    span = collector.current_trace.spans[0]
    assert span.name == "retrieval"
    chunks = span.output["retrieved_chunks"]
    assert chunks == [
        {"chunk_id": "c1", "score": 0.88, "source_path": "concepts/a.md"}
    ]


def test_summarize_chunks_from_dict() -> None:
    rows = summarize_chunks(
        [{"chunk_id": "x", "score": 1.0, "metadata": {"source_path": "p.md"}}]
    )
    assert rows[0]["source_path"] == "p.md"
