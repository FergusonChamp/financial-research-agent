"""LLM 韧性路由与用量采集测试。"""

from __future__ import annotations

import pytest

from agent_base.llm.registry import ProviderRegistry
from agent_base.llm.resilience import ResilientModelRouter, RetryPolicy
from agent_base.llm.router import ModelRoute, ModelRouter
from agent_base.llm.types import (
    ChatMessage,
    ChatRequest,
    ChatResult,
    EmbeddingRequest,
    EmbeddingResult,
    Role,
    TokenUsage,
)
from agent_base.llm.usage import (
    ModelPrice,
    NoOpCostEstimator,
    TableCostEstimator,
    UsageCollector,
)


class FlakyProvider:
    name = "flaky"

    def __init__(self, fail_times: int = 1) -> None:
        self.fail_times = fail_times
        self.calls = 0

    async def achat(self, request: ChatRequest) -> ChatResult:
        self.calls += 1
        if self.calls <= self.fail_times:
            raise RuntimeError("暂时失败")
        return ChatResult(
            message=ChatMessage(role=Role.ASSISTANT, content="ok"),
            model=request.model,
            usage={"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
        )

    async def aembed(self, request: EmbeddingRequest) -> EmbeddingResult:
        return EmbeddingResult(vectors=[[0.1]], model=request.model, usage={"total_tokens": 1})

    async def astream(self, request: ChatRequest):
        yield await self.achat(request)

    async def aclose(self) -> None:
        return None


class FailProvider:
    name = "fail"

    async def achat(self, request: ChatRequest) -> ChatResult:
        raise RuntimeError("主模型失败")

    async def aembed(self, request: EmbeddingRequest) -> EmbeddingResult:
        raise RuntimeError("embed 失败")

    async def astream(self, request: ChatRequest):
        yield await self.achat(request)

    async def aclose(self) -> None:
        return None


class OkProvider:
    name = "ok"

    async def achat(self, request: ChatRequest) -> ChatResult:
        return ChatResult(
            message=ChatMessage(role=Role.ASSISTANT, content="fallback"),
            model=request.model,
            usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        )

    async def aembed(self, request: EmbeddingRequest) -> EmbeddingResult:
        return EmbeddingResult(vectors=[[0.2]], model=request.model)

    async def astream(self, request: ChatRequest):
        yield await self.achat(request)

    async def aclose(self) -> None:
        return None


@pytest.mark.asyncio
async def test_retry_then_success() -> None:
    registry = ProviderRegistry()
    provider = FlakyProvider(fail_times=1)
    registry.register(provider)
    router = ModelRouter(
        registry,
        routes={"chat.default": ModelRoute(alias="chat.default", provider="flaky", model="m1")},
    )
    resilient = ResilientModelRouter(
        router,
        policy=RetryPolicy(max_retries=2, base_delay_seconds=0.01, timeout_seconds=5),
    )
    result = await resilient.achat("chat.default", [ChatMessage(role=Role.USER, content="hi")])
    assert result.message.content == "ok"
    assert resilient.usage_collector.total.total_tokens == 5
    assert provider.calls == 2


@pytest.mark.asyncio
async def test_fallback_alias() -> None:
    registry = ProviderRegistry()
    registry.register(FailProvider())
    registry.register(OkProvider())
    router = ModelRouter(
        registry,
        routes={
            "chat.primary": ModelRoute(alias="chat.primary", provider="fail", model="bad"),
            "chat.backup": ModelRoute(alias="chat.backup", provider="ok", model="good"),
        },
    )
    resilient = ResilientModelRouter(
        router,
        policy=RetryPolicy(
            max_retries=0,
            base_delay_seconds=0.0,
            fallback_aliases=["chat.backup"],
        ),
    )
    result = await resilient.achat("chat.primary", [ChatMessage(role=Role.USER, content="x")])
    assert result.message.content == "fallback"
    assert resilient.usage_collector.call_count == 1


def test_usage_and_cost_estimators() -> None:
    collector = UsageCollector()
    usage = TokenUsage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)
    collector.add("gpt", usage)
    assert collector.total.total_tokens == 1500

    noop = NoOpCostEstimator().estimate("gpt", usage)
    assert noop.cost == 0.0

    table = TableCostEstimator(
        {"gpt": ModelPrice(prompt_per_1k=0.001, completion_per_1k=0.002)}
    )
    record = table.estimate("gpt", usage)
    assert record.cost == pytest.approx(0.001 + 0.001)
