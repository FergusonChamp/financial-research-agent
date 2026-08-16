"""供 OpenAI / Qwen / DeepSeek / Local 共用的 OpenAI 兼容 HTTP 客户端。"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from agent_base.llm.http_settings import (
    build_httpx_timeout,
    describe_proxy_status,
    endpoint_host,
    load_llm_http_settings,
)
from agent_base.llm.types import (
    ChatMessage,
    ChatRequest,
    ChatResult,
    EmbeddingRequest,
    EmbeddingResult,
    Role,
    ToolCall,
)

_RETRYABLE = (
    httpx.ConnectError,
    httpx.RemoteProtocolError,
    httpx.TimeoutException,
)
_BACKOFF_SECONDS = (1.0, 2.0)


def messages_to_openai(messages: list[ChatMessage]) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = []
    for msg in messages:
        item: dict[str, Any] = {"role": msg.role.value}
        if msg.content is not None:
            item["content"] = msg.content
        if msg.name:
            item["name"] = msg.name
        if msg.tool_call_id:
            item["tool_call_id"] = msg.tool_call_id
        if msg.tool_calls:
            item["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": tc.arguments
                        if isinstance(tc.arguments, str)
                        else json.dumps(tc.arguments),
                    },
                }
                for tc in msg.tool_calls
            ]
        payload.append(item)
    return payload


def openai_message_to_chat(raw: dict[str, Any]) -> ChatMessage:
    tool_calls = None
    if raw.get("tool_calls"):
        tool_calls = [
            ToolCall(
                id=tc["id"],
                name=tc["function"]["name"],
                arguments=tc["function"].get("arguments", "{}"),
            )
            for tc in raw["tool_calls"]
        ]
    return ChatMessage(
        role=Role(raw.get("role", "assistant")),
        content=raw.get("content"),
        tool_calls=tool_calls,
    )


class OpenAICompatibleProvider:
    """面向 OpenAI 兼容 chat / embeddings 端点的 HTTP 客户端。"""

    def __init__(
        self,
        *,
        name: str,
        api_key: str,
        base_url: str,
        timeout: float | None = None,
        trust_env: bool | None = None,
        max_retries: int | None = None,
    ) -> None:
        settings = load_llm_http_settings()
        self.name = name
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._trust_env = settings.trust_env if trust_env is None else trust_env
        self._timeout_seconds = (
            settings.timeout_seconds if timeout is None else float(timeout)
        )
        self._max_retries = (
            settings.max_retries if max_retries is None else max(0, int(max_retries))
        )
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            timeout=build_httpx_timeout(self._timeout_seconds),
            trust_env=self._trust_env,
        )

    async def _request_with_retry(
        self,
        method: str,
        path: str,
        **kwargs: Any,
    ) -> httpx.Response:
        """对瞬时传输错误重试；HTTP 4xx（含 400/401/403）不重试。"""
        attempts = self._max_retries + 1
        last_error: BaseException | None = None
        host = endpoint_host(self._base_url)

        for i in range(attempts):
            try:
                resp = await self._client.request(method, path, **kwargs)
                return resp
            except _RETRYABLE as exc:
                last_error = exc
                if i < attempts - 1:
                    delay = _BACKOFF_SECONDS[min(i, len(_BACKOFF_SECONDS) - 1)]
                    await asyncio.sleep(delay)
                    continue
                break

        proxy_status = describe_proxy_status(trust_env=self._trust_env)
        raise RuntimeError(
            f"LLM request failed after {attempts} attempts.\n"
            f"Endpoint: {host}\n"
            f"Proxy environment: {proxy_status}"
        ) from last_error

    async def achat(self, request: ChatRequest) -> ChatResult:
        body: dict[str, Any] = {
            "model": request.model,
            "messages": messages_to_openai(request.messages),
        }
        if request.temperature is not None:
            body["temperature"] = request.temperature
        if request.max_tokens is not None:
            body["max_tokens"] = request.max_tokens
        if request.tools:
            body["tools"] = request.tools
        body.update(request.extra)

        resp = await self._request_with_retry("POST", "/chat/completions", json=body)
        resp.raise_for_status()
        data = resp.json()
        choice = data["choices"][0]["message"]
        usage = data.get("usage") or {}
        return ChatResult(
            message=openai_message_to_chat(choice),
            model=data.get("model", request.model),
            usage={
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "completion_tokens": int(usage.get("completion_tokens", 0)),
                "total_tokens": int(usage.get("total_tokens", 0)),
            },
            raw=data,
        )

    async def aembed(self, request: EmbeddingRequest) -> EmbeddingResult:
        body: dict[str, Any] = {
            "model": request.model,
            "input": request.texts,
        }
        body.update(request.extra)
        resp = await self._request_with_retry("POST", "/embeddings", json=body)
        resp.raise_for_status()
        data = resp.json()
        vectors = [row["embedding"] for row in sorted(data["data"], key=lambda r: r["index"])]
        usage = data.get("usage") or {}
        return EmbeddingResult(
            vectors=vectors,
            model=data.get("model", request.model),
            usage={"total_tokens": int(usage.get("total_tokens", 0))},
        )

    async def astream(self, request: ChatRequest) -> AsyncIterator[ChatResult]:
        result = await self.achat(request)
        yield result

    async def aclose(self) -> None:
        await self._client.aclose()
