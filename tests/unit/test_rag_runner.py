"""RAGRunner / create_rag_runner 单元测试（不连真实 OpenAI / Qdrant）。"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from langgraph_rag.runtime import RAGRunner, RagRuntimeConfig, create_rag_runner


@pytest.mark.asyncio
async def test_rag_runner_returns_answer() -> None:
    graph = MagicMock()
    graph.ainvoke = AsyncMock(return_value={"answer": "test"})
    runner = RAGRunner(graph)
    assert await runner.run("hello") == "test"
    graph.ainvoke.assert_awaited_once_with({"query": "hello"})


@pytest.mark.asyncio
async def test_rag_runner_rejects_blank_query() -> None:
    with pytest.raises(ValueError, match="query"):
        await RAGRunner(MagicMock()).run("  ")


@pytest.mark.asyncio
async def test_rag_runner_missing_answer_raises() -> None:
    graph = MagicMock()
    graph.ainvoke = AsyncMock(return_value={"need_rag": True})
    with pytest.raises(RuntimeError, match="answer"):
        await RAGRunner(graph).run("q")


def test_create_rag_runner_wires_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("dashscope.api_key", "sk-test")
    config = RagRuntimeConfig(
        model_alias="chat.deepseek",
        chat_model="deepseek-v4-pro",
        embedding_model="text-embedding-v3",
        embedding_dimension=8,
        top_k=3,
    )
    fake_graph = MagicMock(name="compiled_graph")

    with (
        patch("langgraph_rag.runtime.factory.OpenAICompatibleEmbedder") as emb_cls,
        patch("langgraph_rag.runtime.factory.QdrantVectorStore") as store_cls,
        patch("langgraph_rag.runtime.factory.VectorRetriever") as ret_cls,
        patch(
            "langgraph_rag.runtime.factory.build_rag_graph",
            return_value=fake_graph,
        ) as build,
    ):
        emb = MagicMock()
        emb.dimension = 8
        emb_cls.return_value = emb
        store = MagicMock()
        store.dimension = 8
        store_cls.return_value = store
        ret_cls.return_value = MagicMock()

        runner = create_rag_runner(config)

    assert isinstance(runner, RAGRunner)
    assert runner._graph is fake_graph
    build.assert_called_once()
    kwargs = build.call_args.kwargs
    assert kwargs["model_alias"] == "chat.deepseek"
    assert kwargs["top_k"] == 3
    emb_cls.assert_called_once()
    assert emb_cls.call_args.kwargs["api_key"] == "sk-test"
    assert emb_cls.call_args.kwargs["dimension"] == 8


def test_create_rag_runner_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("dashscope.api_key", raising=False)
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    monkeypatch.delenv("QWEN_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="API Key"):
        create_rag_runner(RagRuntimeConfig())


def test_config_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_TOP_K", "7")
    monkeypatch.setenv("QDRANT_COLLECTION", "my_cols")
    monkeypatch.setenv("RAG_EMBEDDING_DIMENSION", "512")
    cfg = RagRuntimeConfig.from_env()
    assert cfg.top_k == 7
    assert cfg.qdrant_collection == "my_cols"
    assert cfg.embedding_dimension == 512
