"""Policy-Driven Context 的业务协议。"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Callable, Mapping, Sequence

from agent_base.context import ContextItem


ContextCondition = Callable[["ContextSource"], bool]


@dataclass(frozen=True)
class ContextSource:
    """ContextProvider 的只读输入快照，不触发外部 I/O。"""

    state: Mapping[str, Any]
    memory: Mapping[str, Any] = field(default_factory=dict)
    capabilities: Sequence[Mapping[str, Any] | str] = field(default_factory=tuple)


@dataclass(frozen=True)
class ContextSpec:
    """Policy 中的一条 Provider 调用声明。"""

    provider: str
    item_id: str
    type: str
    priority: int
    max_chars: int = 4000
    options: Mapping[str, Any] = field(default_factory=dict)
    when: ContextCondition | None = None

    def enabled(self, source: ContextSource) -> bool:
        return self.when(source) if self.when is not None else True


@dataclass(frozen=True)
class NodeContextPolicy:
    """节点声明的最小充分 Context 契约。"""

    name: str
    required: tuple[ContextSpec, ...]
    optional: tuple[ContextSpec, ...] = ()
    forbidden: frozenset[str] = frozenset()
    budget_chars: int = 12000

    def with_budget(self, budget_chars: int) -> "NodeContextPolicy":
        return replace(self, budget_chars=budget_chars)


@dataclass(frozen=True)
class ContextBuildResult:
    """Engine 的可审计输出。"""

    items: tuple[ContextItem, ...]
    serialized: str
    budget_chars: int
    char_count: int
    dropped_item_ids: tuple[str, ...] = ()
    missing_item_ids: tuple[str, ...] = ()

    def to_metadata(self, *, prompt_version: str) -> dict[str, Any]:
        return {
            "items": [
                {
                    "id": item.id,
                    "type": item.type,
                    "priority": item.priority,
                    "chars": len(item.content or ""),
                    "provider": item.metadata.get("provider"),
                    "required": bool(item.metadata.get("required")),
                }
                for item in self.items
            ],
            "budget_chars": self.budget_chars,
            "char_count": self.char_count,
            "dropped_item_ids": list(self.dropped_item_ids),
            "missing_item_ids": list(self.missing_item_ids),
            "prompt_version": prompt_version,
        }
