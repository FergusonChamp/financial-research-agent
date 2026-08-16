"""按节点需求筛选 ContextItem（不替换 ContextBuilder）。"""

from __future__ import annotations

from typing import Any, Iterable

from agent_base.context import ContextItem, ContextItemType

# 节点 → 允许的 ContextItem.type（query 映射为 USER）
NODE_ALLOWED_TYPES: dict[str, frozenset[str]] = {
    "generation": frozenset(
        {
            ContextItemType.SYSTEM.value,
            ContextItemType.USER.value,
            ContextItemType.MEMORY.value,
            ContextItemType.RETRIEVAL.value,
            ContextItemType.STATE.value,
            ContextItemType.TOOL.value,
        }
    ),
    "retrieval": frozenset(
        {
            ContextItemType.USER.value,
            ContextItemType.STATE.value,
        }
    ),
    "verification": frozenset(
        {
            ContextItemType.RETRIEVAL.value,
            ContextItemType.SYSTEM.value,
            ContextItemType.MEMORY.value,
        }
    ),
    "direct_answer": frozenset(
        {
            ContextItemType.SYSTEM.value,
            ContextItemType.USER.value,
            ContextItemType.MEMORY.value,
            ContextItemType.STATE.value,
        }
    ),
}


def _as_item(raw: Any) -> ContextItem:
    if isinstance(raw, ContextItem):
        return raw
    if isinstance(raw, dict):
        return ContextItem.model_validate(raw)
    raise TypeError(f"context 元素须为 ContextItem 或 dict，收到 {type(raw)!r}")


def _item_type(item: ContextItem) -> str:
    return str(item.type).lower()


class ContextAssembler:
    """按节点过滤类型，再按 priority 降序排列。"""

    def __init__(
        self,
        *,
        node_allowed_types: dict[str, frozenset[str]] | None = None,
    ) -> None:
        self._policies = dict(node_allowed_types or NODE_ALLOWED_TYPES)

    def assemble(
        self,
        items: Iterable[Any] | None,
        *,
        node: str,
    ) -> list[ContextItem]:
        allowed = self._policies.get(node)
        parsed = [_as_item(x) for x in (items or [])]
        if allowed is not None:
            parsed = [i for i in parsed if _item_type(i) in allowed]
        # priority 高者优先；同分保原序
        indexed = list(enumerate(parsed))
        indexed.sort(key=lambda pair: (-int(pair[1].priority), pair[0]))
        return [item for _, item in indexed]
