"""ModelRouter 单元测试。"""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest

from agent_base.llm.registry import ProviderRegistry
from agent_base.llm.router import ModelRoute, ModelRouter
from agent_base.llm.types import (
    ChatMessage,
    ChatRequest,
    ChatResult,
    EmbeddingRequest,
    EmbeddingResult,
    Role,
)


class StubProvider:
    name = "stub"

    async def achat(self, request: ChatRequest) -> ChatResult:
        return ChatResult(
            message=ChatMessage(role=Role.ASSISTANT, content=f"ok:{request.model}"),
            model=request.model,
            usage={"total_tokens": 1},
        )

    async def aembed(self, request: EmbeddingRequest) -> EmbeddingResult:
        return EmbeddingResult(vectors=[[0.1, 0.2] for _ in request.texts], model=request.model)

    async def astream(self, request: ChatRequest) -> AsyncIterator[ChatResult]:
        yield await self.achat(request)

    async def aclose(self) -> None:
        return None


def test_router_resolve_and_chat() -> None:
    registry = ProviderRegistry()
    registry.register(StubProvider())
    router = ModelRouter(
        registry,
        routes={
            "chat.default": ModelRoute(
                alias="chat.default",
                provider="stub",
                model="stub-model",
                params={"temperature": 0.1},
            )
        },
    )
    provider, route = router.resolve("chat.default")
    assert provider.name == "stub"
    assert route.model == "stub-model"


@pytest.mark.asyncio
async def test_router_achat() -> None:
    registry = ProviderRegistry()
    registry.register(StubProvider())
    router = ModelRouter(
        registry,
        routes={
            "chat.default": ModelRoute(
                alias="chat.default", provider="stub", model="m1", params={}
            )
        },
    )
    result = await router.achat(
        "chat.default",
        [ChatMessage(role=Role.USER, content="hi")],
    )
    assert result.message.content == "ok:m1"


def test_unknown_alias() -> None:
    router = ModelRouter(ProviderRegistry(), routes={})
    with pytest.raises(KeyError, match="未知模型别名"):
        router.resolve("missing")


def test_duplicate_provider_registration() -> None:
    registry = ProviderRegistry()
    registry.register(StubProvider())
    with pytest.raises(ValueError, match="已注册"):
        registry.register(StubProvider())
