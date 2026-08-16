"""模型路由：别名 → 提供者 + 模型 + 参数。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from agent_base.llm.base import LLMProvider
from agent_base.llm.registry import ProviderRegistry
from agent_base.llm.types import (
    ChatMessage,
    ChatRequest,
    ChatResult,
    EmbeddingRequest,
    EmbeddingResult,
)


@dataclass
class ModelRoute:
    """模型别名解析后的路由目标。"""

    alias: str
    provider: str
    model: str
    params: dict[str, Any] = field(default_factory=dict)


class ModelRouter:
    """
    将任务别名（如 chat.default）解析为具体的提供者 + 模型。

    不实现多模型投票 — 由调用方选择一个别名。
    """

    def __init__(
        self,
        registry: ProviderRegistry,
        routes: dict[str, ModelRoute] | None = None,
    ) -> None:
        self.registry = registry
        self._routes: dict[str, ModelRoute] = routes or {}

    def add_route(self, route: ModelRoute) -> None:
        self._routes[route.alias] = route

    def resolve(self, alias: str) -> tuple[LLMProvider, ModelRoute]:
        try:
            route = self._routes[alias]
        except KeyError as exc:
            raise KeyError(f"未知模型别名: {alias}") from exc
        provider = self.registry.get(route.provider)
        return provider, route

    async def achat(self, alias: str, messages: list[ChatMessage], **kwargs: Any) -> ChatResult:
        provider, route = self.resolve(alias)
        params = {**route.params, **kwargs}
        request = ChatRequest(
            messages=messages,
            model=route.model,
            temperature=params.pop("temperature", None),
            max_tokens=params.pop("max_tokens", None),
            tools=params.pop("tools", None),
            extra=params,
        )
        return await provider.achat(request)

    async def aembed(self, alias: str, texts: list[str], **kwargs: Any) -> EmbeddingResult:
        provider, route = self.resolve(alias)
        params = {**route.params, **kwargs}
        request = EmbeddingRequest(texts=texts, model=route.model, extra=params)
        return await provider.aembed(request)

    @classmethod
    def from_yaml(cls, path: str | Path, registry: ProviderRegistry) -> ModelRouter:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        routes: dict[str, ModelRoute] = {}
        for alias, cfg in (data.get("routes") or {}).items():
            routes[alias] = ModelRoute(
                alias=alias,
                provider=cfg["provider"],
                model=cfg["model"],
                params=dict(cfg.get("params") or {}),
            )
        return cls(registry=registry, routes=routes)
