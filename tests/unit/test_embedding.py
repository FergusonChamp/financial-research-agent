"""Embedding 层单元测试。"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from pydantic import ValidationError

from agent_base.llm.http_settings import build_httpx_timeout
from langgraph_rag.retrieval.embedding import (
    BaseEmbedder,
    EmbeddingRecord,
    FakeEmbedder,
    OpenAICompatibleEmbedder,
)


def test_base_embedder_cannot_instantiate() -> None:
    """抽象类不可直接实例化。"""
    with pytest.raises(TypeError):
        BaseEmbedder()  # type: ignore[abstract]


@pytest.mark.asyncio
async def test_fake_embedder_batch_and_deterministic() -> None:
    """FakeEmbedder 应返回正确条数/维数，且同输入同输出。"""
    embedder = FakeEmbedder(dimension=8, model_name="fake")
    assert embedder.dimension == 8
    assert embedder.model_name == "fake"

    empty = await embedder.embed([])
    assert empty == []

    vectors = await embedder.embed(["a", "b"])
    assert len(vectors) == 2
    assert all(len(v) == 8 for v in vectors)
    assert vectors[0] != vectors[1]

    again = await embedder.embed(["a", "b"])
    assert again == vectors


@pytest.mark.asyncio
async def test_openai_compatible_embedder_with_mock_transport() -> None:
    """Mock HTTP 应解析 /embeddings 并按 index 对齐。"""

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/embeddings")
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "text-embedding-3-small"
        assert body["input"] == ["hello", "world"]
        assert body["dimensions"] == 3
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.0, 1.0, 0.0]},
                    {"index": 0, "embedding": [1.0, 0.0, 0.0]},
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(
        transport=transport,
        base_url="https://example.test/v1",
        headers={"Authorization": "Bearer test"},
    )
    embedder = OpenAICompatibleEmbedder(
        api_key="test",
        model="text-embedding-3-small",
        dimension=3,
        base_url="https://example.test/v1",
        client=client,
    )
    try:
        vectors = await embedder.embed(["hello", "world"])
        assert vectors == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        assert embedder.model_name == "text-embedding-3-small"
        assert embedder.dimension == 3
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_openai_compatible_http_error_includes_body() -> None:
    """非 2xx 时应抛出含响应 body 的错误，便于定位 DashScope 400。"""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text='{"error":{"message":"batch too large"}}')

    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(
        transport=transport,
        base_url="https://example.test/v1",
    )
    embedder = OpenAICompatibleEmbedder(
        api_key="test",
        model="m",
        dimension=2,
        client=client,
    )
    try:
        with pytest.raises(httpx.HTTPStatusError, match="batch too large"):
            await embedder.embed(["a"])
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_openai_compatible_empty_input() -> None:
    """空输入不发起无效假设，直接返回空列表。"""
    embedder = OpenAICompatibleEmbedder(
        api_key="test",
        model="m",
        dimension=2,
        client=httpx.AsyncClient(base_url="https://example.test/v1"),
    )
    try:
        assert await embedder.embed([]) == []
    finally:
        await embedder.aclose()


def test_embedder_trust_env_defaults_false(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_TRUST_ENV", raising=False)
    with patch("httpx.AsyncClient") as client_cls:
        client_cls.return_value = MagicMock()
        OpenAICompatibleEmbedder(
            api_key="k",
            model="m",
            dimension=2,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        )
        kwargs = client_cls.call_args.kwargs
        assert kwargs["trust_env"] is False
        timeout = kwargs["timeout"]
        expected = build_httpx_timeout(60.0)
        assert timeout.connect == expected.connect
        assert timeout.read == expected.read


@pytest.mark.asyncio
async def test_embedder_retries_remote_protocol_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LLM_TRUST_ENV", raising=False)
    ok = MagicMock()
    ok.status_code = 200
    ok.json.return_value = {
        "data": [{"index": 0, "embedding": [0.1, 0.2]}],
    }
    embedder = OpenAICompatibleEmbedder(
        api_key="k",
        model="m",
        dimension=2,
        max_retries=2,
        client=MagicMock(),
    )
    embedder._client.post = AsyncMock(  # noqa: SLF001
        side_effect=[httpx.RemoteProtocolError("disconnect"), ok]
    )
    sleep = AsyncMock()
    with patch(
        "langgraph_rag.retrieval.embedding.openai_compatible.asyncio.sleep",
        sleep,
    ):
        vectors = await embedder.embed(["hi"])
    assert vectors == [[0.1, 0.2]]
    assert embedder._client.post.await_count == 2  # noqa: SLF001
    sleep.assert_awaited_once_with(1.0)


def test_embedding_record_ok() -> None:
    """EmbeddingRecord 仅含 chunk_id 引用，不含正文。"""
    record = EmbeddingRecord(
        chunk_id="doc::recursive::0",
        vector=[0.1, 0.2, 0.3],
        model_name="fake",
        dimension=3,
    )
    assert record.chunk_id == "doc::recursive::0"
    dumped = record.model_dump()
    assert "content" not in dumped
    assert set(dumped) == {"chunk_id", "vector", "model_name", "dimension"}


def test_embedding_record_dimension_mismatch() -> None:
    """dimension 与向量长度不一致应失败。"""
    with pytest.raises(ValidationError):
        EmbeddingRecord(
            chunk_id="c1",
            vector=[1.0, 2.0],
            model_name="fake",
            dimension=3,
        )
