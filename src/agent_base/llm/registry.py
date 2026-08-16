"""提供者注册表。"""

from __future__ import annotations

from agent_base.llm.base import LLMProvider


class ProviderRegistry:
    """命名 LLM 提供者的内存注册表。"""

    def __init__(self) -> None:
        self._providers: dict[str, LLMProvider] = {}

    def register(self, provider: LLMProvider, *, name: str | None = None) -> None:
        key = name or provider.name
        if key in self._providers:
            raise ValueError(f"Provider 已注册: {key}")
        self._providers[key] = provider

    def get(self, name: str) -> LLMProvider:
        try:
            return self._providers[name]
        except KeyError as exc:
            raise KeyError(f"未知提供者: {name}") from exc

    def list(self) -> list[str]:
        return sorted(self._providers)

    def clear(self) -> None:
        self._providers.clear()
