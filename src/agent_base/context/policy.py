"""ContextPolicy：对 ContextItem 列表做裁剪与排序（不含 token 预算）。"""

from __future__ import annotations

from dataclasses import dataclass

from agent_base.context.schema import ContextItem, ContextItemType

# 默认类型优先级：数字越小越靠前（在同 priority 时作为次关键字）
_TYPE_RANK: dict[str, int] = {
    ContextItemType.SYSTEM.value: 0,
    ContextItemType.TOOL.value: 1,
    ContextItemType.MEMORY.value: 2,
    ContextItemType.RETRIEVAL.value: 3,
    ContextItemType.STATE.value: 4,
    ContextItemType.USER.value: 5,
}


@dataclass(frozen=True)
class ContextPolicy:
    """轻量裁剪策略：条数上限、单条字符上限、是否按优先级排序。"""

    max_items: int | None = None
    max_chars_per_item: int = 4000
    priority_order: bool = True


def apply_policy(
    items: list[ContextItem],
    policy: ContextPolicy,
) -> list[ContextItem]:
    """应用策略：去空 → 排序 → 截断内容 → 限制条数。

    不做 token 预算、动态分配或语义 rerank。
    """
    cleaned = [it for it in items if it.content and it.content.strip()]

    if policy.priority_order:
        cleaned = sorted(
            cleaned,
            key=lambda it: (
                -it.priority,
                _TYPE_RANK.get(it.type, 100),
                it.id,
            ),
        )

    truncated: list[ContextItem] = []
    limit = policy.max_chars_per_item
    for it in cleaned:
        content = it.content
        if limit > 0 and len(content) > limit:
            content = content[:limit]
        truncated.append(it.model_copy(update={"content": content}))

    if policy.max_items is not None:
        if policy.max_items < 0:
            raise ValueError("max_items 不能为负数")
        truncated = truncated[: policy.max_items]

    return truncated
