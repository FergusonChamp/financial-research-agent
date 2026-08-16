"""在 ContextBuilder 之前选择/压缩 context_items（不改 ContextBuilder）。"""

from __future__ import annotations

from typing import Any


def _item_key(item: Any) -> str:
    if hasattr(item, "content"):
        return str(getattr(item, "content", "") or "").strip()
    if isinstance(item, dict):
        return str(item.get("content") or "").strip()
    return str(item).strip()


def _item_score(item: Any) -> float:
    meta = getattr(item, "metadata", None)
    if meta is None and isinstance(item, dict):
        meta = item.get("metadata")
    if isinstance(meta, dict) and meta.get("score") is not None:
        try:
            return float(meta["score"])
        except (TypeError, ValueError):
            pass
    if isinstance(item, dict) and item.get("score") is not None:
        try:
            return float(item["score"])
        except (TypeError, ValueError):
            pass
    # ContextItem.priority：越高越优先；映射为分数
    priority = getattr(item, "priority", None)
    if priority is None and isinstance(item, dict):
        priority = item.get("priority")
    if priority is not None:
        try:
            return float(priority)
        except (TypeError, ValueError):
            pass
    return 0.0


def _item_chars(item: Any) -> int:
    return len(_item_key(item))


class ContextSelector:
    """去重 + 保高分 + 限制总字符数。"""

    def __init__(self, *, max_chars: int = 4000) -> None:
        self.max_chars = max(1, int(max_chars))

    def select(self, items: list[Any] | None) -> list[Any]:
        raw = list(items or [])
        if not raw:
            return []

        # 按分数降序，同分保原序
        indexed = list(enumerate(raw))
        indexed.sort(key=lambda pair: (-_item_score(pair[1]), pair[0]))

        selected: list[Any] = []
        seen: set[str] = set()
        used = 0
        for _, item in indexed:
            key = _item_key(item)
            if not key or key in seen:
                continue
            n = _item_chars(item)
            if selected and used + n > self.max_chars:
                continue
            if not selected and n > self.max_chars:
                # 至少保留一条（截断由 ContextBuilder 策略处理）
                selected.append(item)
                seen.add(key)
                used += n
                break
            selected.append(item)
            seen.add(key)
            used += n
            if used >= self.max_chars:
                break
        return selected
