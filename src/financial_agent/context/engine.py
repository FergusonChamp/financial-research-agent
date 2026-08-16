"""唯一通用 ContextBuilder Engine。"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from agent_base.context import ContextItem

from financial_agent.context.contracts import (
    ContextBuildResult,
    ContextSource,
    ContextSpec,
    NodeContextPolicy,
)
from financial_agent.context.providers import (
    ContextProviderRegistry,
    create_default_provider_registry,
)


class ContextBuildError(RuntimeError):
    """Context 构建失败。"""


class MissingRequiredContextError(ContextBuildError):
    """必需 Context 缺失。"""


class ForbiddenContextError(ContextBuildError):
    """Policy 产生了明确禁止的 Context。"""


class ContextBudgetError(ContextBuildError):
    """必需 Context 本身超过节点预算。"""


def _as_item(raw: Any) -> ContextItem:
    if isinstance(raw, ContextItem):
        return raw
    if isinstance(raw, dict):
        return ContextItem.model_validate(raw)
    raise TypeError(f"expected ContextItem or dict, got {type(raw)!r}")


def _truncate(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    marker = "\n...[truncated]"
    if max_chars <= len(marker):
        return text[:max_chars]
    return text[: max_chars - len(marker)] + marker


def serialize_context_items(items: Iterable[ContextItem]) -> str:
    """将语义 ContextItem 序列化为唯一 USER context。"""
    return "\n\n".join(
        f"[{item.type}:{item.id}]\n{item.content}" for item in items
    )


class ContextBuilderEngine:
    """按 NodeContextPolicy 调 Provider 并生成最小充分 Context。"""

    def __init__(self, providers: ContextProviderRegistry | None = None) -> None:
        self.providers = providers or create_default_provider_registry()

    def build(
        self,
        policy: NodeContextPolicy,
        source: ContextSource,
    ) -> ContextBuildResult:
        if policy.budget_chars <= 0:
            raise ValueError("Context budget 必须大于 0")

        required, missing = self._collect(
            policy.required,
            source,
            required=True,
            forbidden=policy.forbidden,
        )
        if missing:
            raise MissingRequiredContextError(
                f"{policy.name} 缺少必需 Context: {', '.join(missing)}"
            )
        optional, _ = self._collect(
            policy.optional,
            source,
            required=False,
            forbidden=policy.forbidden,
        )

        required = self._deduplicate(required)
        required_ids = {item.id for item in required}
        optional = [
            item for item in self._deduplicate(optional) if item.id not in required_ids
        ]

        required.sort(key=lambda item: (-int(item.priority), item.id))
        optional.sort(key=lambda item: (-int(item.priority), item.id))

        required_text = serialize_context_items(required)
        if len(required_text) > policy.budget_chars:
            # 按 priority 升序裁剪（先丢低优先级）；永不丢最高优先级项直至单条再截断
            required, budget_dropped = self._fit_required_to_budget(
                required, policy.budget_chars
            )
            required_text = serialize_context_items(required)
            if len(required_text) > policy.budget_chars:
                raise ContextBudgetError(
                    f"{policy.name} required Context 超出预算: "
                    f"{len(required_text)} > {policy.budget_chars}"
                )
        else:
            budget_dropped = []

        selected = list(required)
        dropped: list[str] = list(budget_dropped)
        for item in optional:
            candidate = sorted(
                [*selected, item],
                key=lambda value: (-int(value.priority), value.id),
            )
            if len(serialize_context_items(candidate)) <= policy.budget_chars:
                selected.append(item)
            else:
                dropped.append(item.id)

        selected.sort(key=lambda item: (-int(item.priority), item.id))
        serialized = serialize_context_items(selected)
        return ContextBuildResult(
            items=tuple(selected),
            serialized=serialized,
            budget_chars=policy.budget_chars,
            char_count=len(serialized),
            dropped_item_ids=tuple(dropped),
            missing_item_ids=tuple(missing),
        )

    def _collect(
        self,
        specs: tuple[ContextSpec, ...],
        source: ContextSource,
        *,
        required: bool,
        forbidden: frozenset[str],
    ) -> tuple[list[ContextItem], list[str]]:
        items: list[ContextItem] = []
        missing: list[str] = []
        for spec in specs:
            if not spec.enabled(source):
                continue
            if {
                spec.provider,
                spec.item_id,
                spec.type,
            } & forbidden:
                raise ForbiddenContextError(
                    f"Policy 禁止 Context: {spec.provider}/{spec.item_id}/{spec.type}"
                )
            provider = self.providers.get(spec.provider)
            provided = [
                _as_item(raw)
                for raw in provider(source, spec)
                if raw is not None
            ]
            normalized: list[ContextItem] = []
            for item in provided:
                content = (item.content or "").strip()
                if not content:
                    continue
                if {item.id, item.type} & forbidden:
                    raise ForbiddenContextError(
                        f"Provider {spec.provider} 产生禁止 Context: "
                        f"{item.id}/{item.type}"
                    )
                normalized.append(
                    item.model_copy(
                        update={
                            "content": _truncate(content, spec.max_chars),
                            "priority": spec.priority,
                            "metadata": {
                                **dict(item.metadata or {}),
                                "provider": spec.provider,
                                "required": required,
                            },
                        }
                    )
                )
            if required and not normalized:
                missing.append(spec.item_id)
            items.extend(normalized)
        return items, missing

    @staticmethod
    def _deduplicate(items: list[ContextItem]) -> list[ContextItem]:
        """按 id 去重，保留 priority 更高且先出现的条目。"""
        winners: dict[str, tuple[int, ContextItem]] = {}
        for index, item in enumerate(items):
            current = winners.get(item.id)
            if current is None:
                winners[item.id] = (index, item)
                continue
            _, existing = current
            if item.priority > existing.priority:
                winners[item.id] = (index, item)
        return [value[1] for value in winners.values()]

    @staticmethod
    def _fit_required_to_budget(
        items: list[ContextItem],
        budget_chars: int,
    ) -> tuple[list[ContextItem], list[str]]:
        """裁剪 required：高 priority 优先保留；装不下则丢低优先；首条必要时截断。"""
        if not items:
            return [], []
        ordered = sorted(items, key=lambda item: (-int(item.priority), item.id))
        selected: list[ContextItem] = []
        dropped: list[str] = []
        for index, item in enumerate(ordered):
            candidate = [*selected, item]
            if len(serialize_context_items(candidate)) <= budget_chars:
                selected.append(item)
                continue
            if index == 0:
                header = f"[{item.type}:{item.id}]\n"
                room_for_content = max(32, budget_chars - len(header))
                selected.append(
                    item.model_copy(
                        update={
                            "content": _truncate(item.content or "", room_for_content)
                        }
                    )
                )
            else:
                dropped.append(item.id)
        return selected, dropped


def create_default_context_engine() -> ContextBuilderEngine:
    return ContextBuilderEngine(create_default_provider_registry())


__all__ = [
    "ContextBudgetError",
    "ContextBuildError",
    "ContextBuildResult",
    "ContextBuilderEngine",
    "ContextSource",
    "ForbiddenContextError",
    "MissingRequiredContextError",
    "NodeContextPolicy",
    "create_default_context_engine",
    "serialize_context_items",
]
