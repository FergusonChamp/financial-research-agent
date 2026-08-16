"""Memory → ContextItem（MEMORY）。"""

from __future__ import annotations

from typing import Any

from agent_base.context import ContextItem, ContextItemType
from agent_base.memory.long_term import MemoryRecord


def turns_to_context_items(
    turns: list[dict[str, Any]] | None,
    *,
    priority: int = 40,
    limit: int = 8,
) -> list[ContextItem]:
    """会话 turns → MEMORY ContextItem。"""
    items: list[ContextItem] = []
    recent = list(turns or [])[-limit:]
    for i, turn in enumerate(recent):
        role = str(turn.get("role") or "user")
        content = str(turn.get("content") or "").strip()
        if not content:
            continue
        items.append(
            ContextItem(
                id=f"stm-{i}-{role}",
                type=ContextItemType.MEMORY.value,
                content=f"[{role}] {content}",
                priority=priority,
                metadata={"memory_kind": "short_term", "role": role},
            )
        )
    return items


def records_to_context_items(
    records: list[MemoryRecord] | None,
    *,
    priority: int = 55,
) -> list[ContextItem]:
    """长期记忆记录 → MEMORY ContextItem。"""
    items: list[ContextItem] = []
    for rec in records or []:
        text = str(rec.content or "").strip()
        if not text:
            continue
        items.append(
            ContextItem(
                id=f"ltm-{rec.id}",
                type=ContextItemType.MEMORY.value,
                content=text,
                priority=priority + int(float(rec.score) * 10),
                metadata={
                    "memory_kind": "long_term",
                    "score": rec.score,
                    **dict(rec.metadata or {}),
                },
            )
        )
    return items
