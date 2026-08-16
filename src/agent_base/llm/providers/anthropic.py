"""Anthropic Claude 提供者。"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from typing import Any

import httpx

from agent_base.llm.types import (
    ChatMessage,
    ChatRequest,
    ChatResult,
    EmbeddingRequest,
    EmbeddingResult,
    Role,
)


class AnthropicProvider:
    """Claude Messages API 适配器。"""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = "https://api.anthropic.com",
        timeout: float = 60.0,
        name: str = "anthropic",
        api_version: str = "2023-06-01",
    ) -> None:
        self.name = name
        self._api_key = api_key or os.getenv("ANTHROPIC_API_KEY", "")
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers={
                "x-api-key": self._api_key,
                "anthropic-version": api_version,
                "content-type": "application/json",
            },
            timeout=timeout,
        )

    def _split_system(self, messages: list[ChatMessage]) -> tuple[str | None, list[dict[str, Any]]]:
        system_parts: list[str] = []
        converted: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role == Role.SYSTEM:
                if msg.content:
                    system_parts.append(msg.content)
                continue
            role = "assistant" if msg.role == Role.ASSISTANT else "user"
            if msg.role == Role.TOOL:
                role = "user"
                content = f"[tool_result id={msg.tool_call_id}] {msg.content or ''}"
            else:
                content = msg.content or ""
            converted.append({"role": role, "content": content})
        system = "\n\n".join(system_parts) if system_parts else None
        return system, converted

    async def achat(self, request: ChatRequest) -> ChatResult:
        system, messages = self._split_system(request.messages)
        body: dict[str, Any] = {
            "model": request.model,
            "messages": messages,
            "max_tokens": request.max_tokens or 1024,
        }
        if system:
            body["system"] = system
        if request.temperature is not None:
            body["temperature"] = request.temperature
        body.update(request.extra)

        resp = await self._client.post("/v1/messages", json=body)
        resp.raise_for_status()
        data = resp.json()
        text_parts = [
            block.get("text", "")
            for block in data.get("content", [])
            if block.get("type") == "text"
        ]
        usage = data.get("usage") or {}
        return ChatResult(
            message=ChatMessage(role=Role.ASSISTANT, content="".join(text_parts)),
            model=data.get("model", request.model),
            usage={
                "prompt_tokens": int(usage.get("input_tokens", 0)),
                "completion_tokens": int(usage.get("output_tokens", 0)),
                "total_tokens": int(usage.get("input_tokens", 0))
                + int(usage.get("output_tokens", 0)),
            },
            raw=data,
        )

    async def aembed(self, request: EmbeddingRequest) -> EmbeddingResult:
        raise NotImplementedError("Anthropic 提供者在 Phase 1 不支持 embeddings")

    async def astream(self, request: ChatRequest) -> AsyncIterator[ChatResult]:
        result = await self.achat(request)
        yield result

    async def aclose(self) -> None:
        await self._client.aclose()
