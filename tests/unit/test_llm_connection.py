"""LLM HTTP 连通性：trust_env / timeout / retry（无真实 API）。"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from agent_base.llm.http_settings import (
    build_httpx_timeout,
    load_llm_http_settings,
    proxy_env_detected,
)
from agent_base.llm.providers._openai_compat import OpenAICompatibleProvider
from agent_base.llm.types import ChatMessage, ChatRequest, Role


def _provider(**kwargs: object) -> OpenAICompatibleProvider:
    return OpenAICompatibleProvider(
        name="test",
        api_key="sk-test",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        **kwargs,  # type: ignore[arg-type]
    )


def test_trust_env_defaults_false(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_TRUST_ENV", raising=False)
    assert load_llm_http_settings().trust_env is False
    with patch("httpx.AsyncClient") as client_cls:
        client_cls.return_value = MagicMock()
        _provider()
        kwargs = client_cls.call_args.kwargs
        assert kwargs["trust_env"] is False


def test_trust_env_true_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_TRUST_ENV", "true")
    assert load_llm_http_settings().trust_env is True
    with patch("httpx.AsyncClient") as client_cls:
        client_cls.return_value = MagicMock()
        _provider()
        assert client_cls.call_args.kwargs["trust_env"] is True


def test_structured_timeout_passed_to_client(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_TIMEOUT_SECONDS", raising=False)
    with patch("httpx.AsyncClient") as client_cls:
        client_cls.return_value = MagicMock()
        _provider()
        timeout = client_cls.call_args.kwargs["timeout"]
        assert isinstance(timeout, httpx.Timeout)
        expected = build_httpx_timeout(60.0)
        assert timeout.connect == expected.connect
        assert timeout.read == expected.read
        assert timeout.write == expected.write
        assert timeout.pool == expected.pool


def test_proxy_env_detected(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        monkeypatch.delenv(key, raising=False)
    assert proxy_env_detected() is False
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:7890")
    assert proxy_env_detected() is True


def _ok_response() -> MagicMock:
    resp = MagicMock()
    resp.raise_for_status = MagicMock()
    resp.json.return_value = {
        "model": "qwen-plus",
        "choices": [{"message": {"role": "assistant", "content": "OK"}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    return resp


@pytest.mark.asyncio
async def test_retry_remote_protocol_then_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LLM_TRUST_ENV", raising=False)
    provider = _provider(max_retries=2)
    ok = _ok_response()
    provider._client.request = AsyncMock(  # noqa: SLF001
        side_effect=[httpx.RemoteProtocolError("disconnected"), ok]
    )
    sleep = AsyncMock()
    with patch("agent_base.llm.providers._openai_compat.asyncio.sleep", sleep):
        result = await provider.achat(
            ChatRequest(
                model="qwen-plus",
                messages=[ChatMessage(role=Role.USER, content="hi")],
            )
        )
    assert result.message.content == "OK"
    assert provider._client.request.await_count == 2  # noqa: SLF001
    sleep.assert_awaited_once_with(1.0)
    await provider.aclose()


@pytest.mark.asyncio
async def test_timeout_exhausts_with_rich_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:8080")
    monkeypatch.setenv("LLM_TRUST_ENV", "false")
    provider = _provider(max_retries=2)
    provider._client.request = AsyncMock(  # noqa: SLF001
        side_effect=httpx.ReadTimeout("timed out")
    )
    sleep = AsyncMock()
    with patch("agent_base.llm.providers._openai_compat.asyncio.sleep", sleep):
        with pytest.raises(RuntimeError, match="LLM request failed after 3 attempts") as ei:
            await provider.achat(
                ChatRequest(
                    model="qwen-plus",
                    messages=[ChatMessage(role=Role.USER, content="hi")],
                )
            )
    msg = str(ei.value)
    assert "dashscope.aliyuncs.com" in msg
    assert "proxy env vars present but ignored" in msg
    assert provider._client.request.await_count == 3  # noqa: SLF001
    assert sleep.await_count == 2
    await provider.aclose()


@pytest.mark.asyncio
async def test_http_400_not_retried() -> None:
    provider = _provider(max_retries=2)
    req = httpx.Request("POST", "https://example.com/chat/completions")
    resp = httpx.Response(400, request=req, text="bad request")
    provider._client.request = AsyncMock(return_value=resp)  # noqa: SLF001
    sleep = AsyncMock()
    with patch("agent_base.llm.providers._openai_compat.asyncio.sleep", sleep):
        with pytest.raises(httpx.HTTPStatusError):
            await provider.achat(
                ChatRequest(
                    model="qwen-plus",
                    messages=[ChatMessage(role=Role.USER, content="hi")],
                )
            )
    assert provider._client.request.await_count == 1  # noqa: SLF001
    sleep.assert_not_awaited()
    await provider.aclose()
