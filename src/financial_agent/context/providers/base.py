"""ContextProvider 协议与注册表。"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from agent_base.context import ContextItem

from financial_agent.context.contracts import ContextSource, ContextSpec


class ContextProvider(Protocol):
    """从只读来源提取语义 ContextItem。"""

    def __call__(
        self,
        source: ContextSource,
        spec: ContextSpec,
    ) -> list[ContextItem]: ...


class ContextProviderRegistry:
    """Provider 名称到可复用提取器的映射。"""

    def __init__(self) -> None:
        self._providers: dict[str, ContextProvider] = {}

    def register(
        self,
        name: str,
        provider: ContextProvider | Callable,
    ) -> None:
        key = name.strip()
        if not key:
            raise ValueError("ContextProvider 名称不能为空")
        if key in self._providers:
            raise ValueError(f"ContextProvider 已注册: {key}")
        self._providers[key] = provider

    def get(self, name: str) -> ContextProvider:
        try:
            return self._providers[name]
        except KeyError as exc:
            raise KeyError(f"未注册 ContextProvider: {name}") from exc

    @property
    def names(self) -> frozenset[str]:
        return frozenset(self._providers)
