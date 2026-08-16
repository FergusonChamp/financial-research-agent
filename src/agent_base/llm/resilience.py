"""模型路由的韧性包装：超时、重试、回退与用量采集。"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

from agent_base.llm.router import ModelRouter
from agent_base.llm.types import ChatMessage, ChatResult, EmbeddingResult
from agent_base.llm.usage import CostTracker, NoOpCostEstimator, UsageCollector


@dataclass
class RetryPolicy:
    """重试策略。"""

    max_retries: int = 2
    base_delay_seconds: float = 0.1
    timeout_seconds: float | None = 60.0
    # 主别名失败后依次尝试的回退别名
    fallback_aliases: list[str] = field(default_factory=list)


class ResilientModelRouter:
    """
    包装 ModelRouter，提供超时 / 重试 / fallback，并采集 Token 与成本。

    不修改底层 Provider 实现。
    """

    def __init__(
        self,
        router: ModelRouter,
        *,
        policy: RetryPolicy | None = None,
        usage_collector: UsageCollector | None = None,
        cost_tracker: CostTracker | None = None,
    ) -> None:
        self.router = router
        self.policy = policy or RetryPolicy()
        self.usage_collector = usage_collector or UsageCollector()
        self.cost_tracker = cost_tracker or CostTracker(estimator=NoOpCostEstimator())

    async def achat(
        self,
        alias: str,
        messages: list[ChatMessage],
        **kwargs: Any,
    ) -> ChatResult:
        aliases = [alias, *self.policy.fallback_aliases]
        last_error: Exception | None = None
        for current in aliases:
            try:
                result = await self._call_with_retry(
                    lambda a=current: self.router.achat(a, messages, **kwargs),
                )
                usage = result.to_token_usage()
                self.usage_collector.add(result.model, usage)
                self.cost_tracker.track(result.model, usage)
                return result
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                continue
        raise RuntimeError(f"全部模型别名调用失败: {aliases}") from last_error

    async def aembed(self, alias: str, texts: list[str], **kwargs: Any) -> EmbeddingResult:
        aliases = [alias, *self.policy.fallback_aliases]
        last_error: Exception | None = None
        for current in aliases:
            try:
                result = await self._call_with_retry(
                    lambda a=current: self.router.aembed(a, texts, **kwargs),
                )
                usage = result.to_token_usage()
                self.usage_collector.add(result.model, usage)
                self.cost_tracker.track(result.model, usage)
                return result
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                continue
        raise RuntimeError(f"全部模型别名调用失败: {aliases}") from last_error

    async def _call_with_retry(self, factory):
        attempts = self.policy.max_retries + 1
        last_error: Exception | None = None
        for i in range(attempts):
            try:
                if self.policy.timeout_seconds is not None:
                    return await asyncio.wait_for(
                        factory(),
                        timeout=self.policy.timeout_seconds,
                    )
                return await factory()
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if i < attempts - 1:
                    delay = self.policy.base_delay_seconds * (2**i)
                    await asyncio.sleep(delay)
        assert last_error is not None
        raise last_error
