"""Final completion：Rewrite / Decompose / HyDE / STM / Trace scores / Matrix。"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent_base.llm.types import ChatMessage, ChatResult, Role
from langgraph_rag.agent.nodes import create_save_memory_node
from langgraph_rag.agent.tracing_wrap import extract_span_io
from langgraph_rag.agent.workflow import build_rag_graph
from langgraph_rag.experiments.config import generate_matrix_configs
from langgraph_rag.memory import ConversationMemoryAdapter
from langgraph_rag.query import LLMQueryRewriter, QueryDecomposer, looks_complex
from langgraph_rag.retrieval.strategies import (
    HyDERetrievalStrategy,
    create_retrieval_strategy,
)
from langgraph_rag.retrieval.vectorstore.schema import VectorSearchResult
from rag_app.config import AppState, reset_app_state_for_tests
from rag_app.evaluation_service import load_evaluation_summary
from rag_app.trace_curated import build_curated_trace


@pytest.mark.asyncio
async def test_llm_rewrite_fallback() -> None:
    router = MagicMock()
    router.achat = AsyncMock(side_effect=RuntimeError("boom"))
    rr = LLMQueryRewriter(router, model_alias="m", enabled=True)
    out = await rr.rewrite("What is   checkpoint???")
    assert out == "What is checkpoint?"


@pytest.mark.asyncio
async def test_llm_rewrite_success() -> None:
    router = MagicMock()
    router.achat = AsyncMock(
        return_value=ChatResult(
            message=ChatMessage(role=Role.ASSISTANT, content="LangGraph checkpoint"),
            model="m",
            usage={},
            raw={},
        )
    )
    out = await LLMQueryRewriter(router, enabled=True).rewrite("what is checkpoint")
    assert "checkpoint" in out.lower()


def test_decompose_simple_skips() -> None:
    assert looks_complex("What is checkpoint?") is False


@pytest.mark.asyncio
async def test_decompose_complex() -> None:
    router = MagicMock()
    router.achat = AsyncMock(
        return_value=ChatResult(
            message=ChatMessage(
                role=Role.ASSISTANT,
                content="What is a checkpoint?\nHow does persistence work?",
            ),
            model="m",
            usage={},
            raw={},
        )
    )
    q = (
        "What is a checkpoint in LangGraph and how does persistence "
        "compare to memory?"
    )
    out = await QueryDecomposer(router, enabled=True).decompose(q)
    assert len(out) >= 2


@pytest.mark.asyncio
async def test_hyde_strategy_mock() -> None:
    retriever = MagicMock()
    retriever.retrieve = AsyncMock(
        return_value=[
            VectorSearchResult(chunk_id="c1", score=0.9, content="hypo hit")
        ]
    )
    router = MagicMock()
    router.achat = AsyncMock(
        return_value=ChatResult(
            message=ChatMessage(
                role=Role.ASSISTANT,
                content="A checkpoint stores graph state between steps.",
            ),
            model="m",
            usage={},
            raw={},
        )
    )
    strategy = HyDERetrievalStrategy(retriever, router, model_alias="m")
    out = await strategy.retrieve(["What is checkpoint?"], top_k=3)
    assert out[0].chunk_id == "c1"
    # HyDE 用假设文档检索，不是原 query
    call_q = retriever.retrieve.await_args.args[0]
    assert "checkpoint" in call_q.lower() or "graph" in call_q.lower()

    factory = create_retrieval_strategy(
        "hyde",
        retriever=retriever,
        model_router=router,
    )
    assert factory.name == "hyde"


@pytest.mark.asyncio
async def test_app_stm_shared_across_invokes() -> None:
    reset_app_state_for_tests()
    app = AppState()
    mem = app.conversation_memory
    await mem.append_turn("conv1", "user", "first question")
    await mem.append_turn("conv1", "assistant", "first answer")

    strategy = MagicMock()
    strategy.name = "dense"
    strategy.retrieve = AsyncMock(
        return_value=[
            VectorSearchResult(
                chunk_id="c1",
                score=0.9,
                content="LangGraph checkpoint stores state",
            )
        ]
    )
    model_router = MagicMock()
    model_router.achat = AsyncMock(
        return_value=ChatResult(
            message=ChatMessage(role=Role.ASSISTANT, content="ok"),
            model="m",
            usage={},
            raw={},
        )
    )
    graph = build_rag_graph(
        retriever=MagicMock(),
        model_router=model_router,
        model_alias="m",
        retrieval_strategy=strategy,
        conversation_memory=mem,
    )
    out = await graph.ainvoke(
        {
            "query": "What is checkpoint in LangGraph?",
            "metadata": {"session_id": "conv1"},
        }
    )
    assert out.get("answer")
    items = out.get("context_items") or []
    mem_texts = [
        getattr(i, "content", "") if not isinstance(i, dict) else i.get("content", "")
        for i in items
    ]
    assert any("first question" in str(t) for t in mem_texts)


@pytest.mark.asyncio
async def test_direct_path_loads_memory_between_turns() -> None:
    memory = ConversationMemoryAdapter()
    router = MagicMock()

    async def answer(_alias: str, messages: list[ChatMessage]) -> ChatResult:
        text = "\n".join(message.content for message in messages)
        content = "Your name is Tom." if "Tom" in text and "What is my name?" in text else "Noted."
        return ChatResult(
            message=ChatMessage(role=Role.ASSISTANT, content=content),
            model="m",
            usage={},
            raw={},
        )

    router.achat = AsyncMock(side_effect=answer)
    graph = build_rag_graph(
        retriever=MagicMock(),
        model_router=router,
        model_alias="m",
        conversation_memory=memory,
    )
    base = {"metadata": {"session_id": "direct-memory"}}
    first = await graph.ainvoke({**base, "query": "My name is Tom"})
    second = await graph.ainvoke({**base, "query": "What is my name?"})

    assert first["need_rag"] is False
    assert second["need_rag"] is False
    assert "Tom" in second["answer"]
    assert router.achat.await_count == 2


@pytest.mark.asyncio
async def test_save_memory_writes_ltm_user_message() -> None:
    ltm = MagicMock()
    ltm.write = AsyncMock()
    node = create_save_memory_node(
        ConversationMemoryAdapter(),
        long_term=ltm,
    )
    await node(
        {
            "query": "I prefer concise answers",
            "answer": "Noted.",
            "metadata": {"session_id": "s1", "tenant_id": "t1"},
        }
    )

    record = ltm.write.await_args.args[0]
    assert record.content == "I prefer concise answers"
    assert record.metadata["session_id"] == "s1"
    assert record.metadata["source"] == "conversation"
    assert record.metadata["timestamp"]
    assert ltm.write.await_args.kwargs["tenant_id"] == "t1"


def test_curated_trace_builds_pipeline_summary() -> None:
    raw = {
        "trace_id": "trace-1",
        "query": "What is checkpoint?",
        "status": "ok",
        "metadata": {
            "session_id": "s1",
            "retrieval_method": "hyde",
            "reranker": "passthrough",
        },
        "spans": [
            {
                "name": "router",
                "duration_ms": 1,
                "output": {"need_rag": True, "reason": "knowledge", "route": "rag"},
            },
            {
                "name": "load_memory",
                "duration_ms": 2,
                "output": {"stm_hits": 2, "ltm_hits": 1, "memory_items": []},
            },
            {
                "name": "query_enhancer",
                "duration_ms": 3,
                "input": {"query": "What is checkpoint?"},
                "output": {"rewritten_queries": ["checkpoint", "graph checkpoint"]},
            },
            {
                "name": "retrieval",
                "duration_ms": 4,
                "input": {"queries": ["checkpoint", "graph checkpoint"]},
                "output": {
                    "retrieved_chunks": [
                        {
                            "chunk_id": "c1",
                            "score": 0.9,
                            "source_path": "guide.md",
                            "chunk_strategy": "semantic",
                            "hyde_queries_count": 2,
                        }
                    ]
                },
                "metadata": {"strategy": "hyde"},
            },
            {
                "name": "rerank",
                "duration_ms": 1,
                "output": {"before_scores": [{"chunk_id": "c1"}], "after_scores": [{"chunk_id": "c1"}]},
            },
            {
                "name": "context",
                "duration_ms": 1,
                "output": {
                    "final_context_count": 1,
                    "context_items": [{"type": "retrieval", "id": "c1"}],
                },
            },
            {
                "name": "generation",
                "duration_ms": 5,
                "output": {"answer": "A checkpoint persists state."},
                "metadata": {"model_alias": "m"},
            },
            {
                "name": "verification",
                "duration_ms": 1,
                "output": {"verified": True, "confidence": 0.8, "reason": "supported"},
            },
        ],
    }
    curated = build_curated_trace(raw)
    assert curated["overview"]["final_answer"].startswith("A checkpoint")
    assert curated["overview"]["latency_ms"] == 18
    assert curated["pipeline"]["memory"]["stm_hits"] == 2
    assert curated["pipeline"]["retrieval"]["hyde_queries_count"] == 2
    assert curated["pipeline"]["context"]["grouped_by_type"]["retrieval"]
    assert curated["pipeline"]["verification"]["verified"] is True


@pytest.mark.asyncio
async def test_hyde_multi_query_merges_best_scores() -> None:
    retriever = MagicMock()
    retriever.retrieve = AsyncMock(
        side_effect=[
            [
                VectorSearchResult(chunk_id="shared", score=0.5, content="first"),
                VectorSearchResult(chunk_id="only-a", score=0.7, content="a"),
            ],
            [
                VectorSearchResult(chunk_id="shared", score=0.9, content="better"),
                VectorSearchResult(chunk_id="only-b", score=0.6, content="b"),
            ],
        ]
    )
    router = MagicMock()
    router.achat = AsyncMock(
        side_effect=[
            ChatResult(
                message=ChatMessage(role=Role.ASSISTANT, content="hypothesis a"),
                model="m",
                usage={},
                raw={},
            ),
            ChatResult(
                message=ChatMessage(role=Role.ASSISTANT, content="hypothesis b"),
                model="m",
                usage={},
                raw={},
            ),
        ]
    )
    out = await HyDERetrievalStrategy(retriever, router).retrieve(
        ["query a", "query b"], top_k=3
    )
    assert retriever.retrieve.await_count == 2
    assert [hit.chunk_id for hit in out].count("shared") == 1
    assert out[0].chunk_id == "shared"
    assert out[0].score == 0.9
    assert all(hit.metadata["hyde_queries_count"] == 2 for hit in out)


def test_rerank_trace_scores() -> None:
    before = [
        VectorSearchResult(chunk_id="a", score=0.1, content="a"),
        VectorSearchResult(chunk_id="b", score=0.2, content="b"),
    ]
    after = [VectorSearchResult(chunk_id="b", score=0.9, content="b")]
    _, out, _ = extract_span_io(
        "rerank",
        {"retrieved_chunks": before},
        {"retrieved_chunks": after},
    )
    assert out["before_scores"][0]["chunk_id"] == "a"
    assert out["after_scores"][0]["score"] == 0.9


def test_matrix_configs_cover_axes() -> None:
    configs = generate_matrix_configs()
    chunks = {c.chunk_strategy for c in configs}
    retrievals = {c.retrieval_strategy for c in configs}
    assert {"recursive", "semantic", "parent_child"} <= chunks
    assert {"dense", "hybrid", "hyde"} <= retrievals
    assert any(c.rerank for c in configs)
    assert any(not c.rerank for c in configs)


def test_evaluation_summary_reads_matrix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eval_dir = tmp_path / "evaluation" / "results"
    eval_dir.mkdir(parents=True)
    payload = {
        "kind": "matrix",
        "dataset": "data/evaluation/rag_benchmark_questions.json",
        "generated_at": "2026-07-31T00:00:00+00:00",
        "experiments": [
            {
                "experiment_id": "matrix_recursive_dense_nor",
                "label": "recursive+dense",
                "config": {
                    "chunk_strategy": "recursive",
                    "retrieval_strategy": "dense",
                    "rerank": False,
                    "top_k": 5,
                },
                "aggregates": {
                    "recall_at_k": 0.5,
                    "mrr": 0.4,
                    "latency_ms": 120,
                    "citation_accuracy": 0.3,
                },
            },
            {
                "experiment_id": "matrix_recursive_hybrid_rer",
                "label": "recursive+hybrid",
                "config": {
                    "chunk_strategy": "recursive",
                    "retrieval_strategy": "hybrid",
                    "rerank": True,
                    "top_k": 5,
                },
                "aggregates": {
                    "recall_at_k": 0.6,
                    "mrr": 0.5,
                    "latency_ms": 180,
                    "citation_accuracy": 0.4,
                },
            },
        ],
    }
    (eval_dir / "rag_matrix_latest.json").write_text(
        __import__("json").dumps(payload), encoding="utf-8"
    )
    monkeypatch.setattr(
        "rag_app.evaluation_service.EVAL_RESULTS_DIR", eval_dir
    )
    monkeypatch.setattr(
        "rag_app.evaluation_service.RESULTS_DIR", tmp_path / "experiments" / "results"
    )
    (tmp_path / "experiments" / "results").mkdir(parents=True)
    summary = load_evaluation_summary()
    assert summary["available"] is True
    assert summary["kind"] == "matrix"
    assert summary["hint"] is None
    row = summary["experiments"][0]
    assert row["chunk_strategy"] == "recursive"
    assert row["retrieval_strategy"] == "dense"
    assert row["rerank"] is False
    assert row["recall"] == 0.5
    assert row["mrr"] == 0.4
    assert row["latency_ms"] == 120
    assert row["citation_accuracy"] == 0.3


@pytest.mark.asyncio
async def test_query_enhancer_node_with_rewrite() -> None:
    from langgraph_rag.agent.nodes import create_query_enhancer_node

    router = MagicMock()
    router.achat = AsyncMock(
        return_value=ChatResult(
            message=ChatMessage(role=Role.ASSISTANT, content="checkpoint LangGraph"),
            model="m",
            usage={},
            raw={},
        )
    )
    node = create_query_enhancer_node(
        rewriter=LLMQueryRewriter(router, enabled=True),
        decomposer=QueryDecomposer(router, enabled=False),
    )
    out = await node({"query": "What is checkpoint?", "need_rag": True})
    assert out["rewritten_queries"]
    assert any(
        getattr(i, "type", None) == "state" or (isinstance(i, dict) and i.get("type") == "state")
        for i in out["context_items"]
    )


def test_index_chunk_params_match_collections() -> None:
    from rag_app.chunk_params import (
        INDEX_CHUNK_COLLECTIONS,
        INDEX_CHUNK_OVERLAP,
        INDEX_CHUNK_SIZE,
        chunker_config_for_strategy,
        experiment_config_for_strategy,
    )
    from rag_app.config import DEFAULT_CHUNK_COLLECTIONS

    assert INDEX_CHUNK_COLLECTIONS == DEFAULT_CHUNK_COLLECTIONS
    cfg = chunker_config_for_strategy("recursive")
    assert cfg.chunk_size == INDEX_CHUNK_SIZE
    assert cfg.chunk_overlap == INDEX_CHUNK_OVERLAP
    assert cfg.chunk_size != 500
    semantic = experiment_config_for_strategy("semantic")
    assert semantic.collection_name == INDEX_CHUNK_COLLECTIONS["semantic"]
    parent = chunker_config_for_strategy("parent_child")
    assert parent.parent_size == 2000
    assert parent.child_size == 500


def test_bm25_empty_corpus_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from langgraph_rag.runtime.config import RagRuntimeConfig
    from langgraph_rag.runtime.factory import _load_bm25_chunks

    empty = tmp_path / "empty_chunks"
    empty.mkdir()
    cfg = RagRuntimeConfig(
        retrieval_strategy="bm25",
        bm25_chunks_dir=str(empty),
        qdrant_collection="rag_exp_recursive_s800_o100",
    )
    with pytest.raises(ValueError, match="语料目录为空"):
        _load_bm25_chunks(cfg)

    missing = tmp_path / "missing_dir"
    cfg2 = cfg.model_copy(update={"bm25_chunks_dir": str(missing)})
    with pytest.raises(ValueError, match="未找到"):
        _load_bm25_chunks(cfg2)


def test_session_accepts_multi_query() -> None:
    reset_app_state_for_tests()
    app = AppState()
    app.apply_session_updates({"retrieval_strategy": "multi_query"})
    assert app.retrieval_strategy == "multi_query"
    assert app.build_rag_config().retrieval_strategy == "multi_query"


def test_evaluation_stage_not_disguised_as_matrix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    exp_dir = tmp_path / "experiments" / "results"
    exp_dir.mkdir(parents=True)
    eval_dir = tmp_path / "evaluation" / "results"
    eval_dir.mkdir(parents=True)
    (exp_dir / "latest.json").write_text(
        __import__("json").dumps(
            {
                "experiments": [
                    {
                        "experiment_id": "stage_a_recursive",
                        "config": {
                            "chunk_strategy": "recursive",
                            "retrieval_strategy": "dense",
                            "rerank": False,
                        },
                        "aggregates": {"recall_at_k": 0.9, "mrr": 0.8},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr("rag_app.evaluation_service.EVAL_RESULTS_DIR", eval_dir)
    monkeypatch.setattr("rag_app.evaluation_service.RESULTS_DIR", exp_dir)
    summary = load_evaluation_summary()
    assert summary["available"] is True
    assert summary["kind"] == "stage"
    assert summary["hint"]
    assert "Matrix" in summary["hint"] or "matrix" in summary["hint"].lower()


def test_trace_api_returns_curated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient

    from rag_app.api.server import app

    tid = "curated-1"
    payload = {
        "trace_id": tid,
        "query": "What is checkpoint?",
        "status": "ok",
        "metadata": {"session_id": "s1", "retrieval_method": "dense"},
        "spans": [
            {
                "name": "router",
                "duration_ms": 1,
                "output": {"need_rag": True, "reason": "default", "route": "rag"},
            },
            {
                "name": "generation",
                "duration_ms": 2,
                "output": {"answer": "A checkpoint persists state."},
                "metadata": {"model_alias": "m"},
            },
        ],
    }
    path = tmp_path / f"trace_{tid}.json"
    path.write_text(__import__("json").dumps(payload), encoding="utf-8")
    monkeypatch.setattr("rag_app.api.routes_traces.list_traces", lambda limit=50: [])
    monkeypatch.setattr(
        "rag_app.api.routes_traces.get_trace",
        lambda trace_id: payload if trace_id == tid else None,
    )
    client = TestClient(app)
    res = client.get(f"/api/traces/{tid}")
    assert res.status_code == 200
    body = res.json()
    assert "raw" in body and "curated" in body
    assert body["curated"]["overview"]["final_answer"].startswith("A checkpoint")
    assert body["curated"]["pipeline"]["router"]["need_rag"] is True


@pytest.mark.asyncio
async def test_stream_chat_does_not_double_ainvoke() -> None:
    from rag_app.chat_service import stream_chat
    from rag_app.config import DEFAULT_CHUNK_COLLECTIONS

    state = AppState()
    state._known_collections = {DEFAULT_CHUNK_COLLECTIONS["recursive"]}
    ainvoke_calls = {"n": 0}

    class FakeGraph:
        async def astream(self, *_a, **_k):
            yield {"router": {"need_rag": True}}
            # 故意不产出 answer

        async def ainvoke(self, *_a, **_k):
            ainvoke_calls["n"] += 1
            return {"answer": "should-not-run"}

    runner = MagicMock()
    runner._graph = FakeGraph()
    runner._collector = None
    runner._storage = None
    events = [e async for e in stream_chat("q", state=state, runner=runner)]
    assert ainvoke_calls["n"] == 0
    assert any(e.get("type") == "error" for e in events)
