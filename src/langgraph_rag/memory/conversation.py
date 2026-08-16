"""短期记忆 adapter：会话 turns，复用 agent_base ShortTermMemory。"""

from __future__ import annotations

from typing import Any

from agent_base.memory.short_term import InMemoryShortTermMemory, ShortTermMemory

_TURNS_KEY = "conversation_turns"


class ConversationMemoryAdapter:
    """在 ShortTermMemory 上读写 conversation turns。"""

    def __init__(
        self,
        store: ShortTermMemory | None = None,
        *,
        max_turns: int = 20,
    ) -> None:
        self._store: ShortTermMemory = store or InMemoryShortTermMemory()
        self._max_turns = max(1, int(max_turns))

    @property
    def store(self) -> ShortTermMemory:
        return self._store

    async def get_turns(self, session_id: str) -> list[dict[str, Any]]:
        raw = await self._store.get(session_id, _TURNS_KEY)
        if not raw:
            return []
        if not isinstance(raw, list):
            return []
        return [dict(x) for x in raw if isinstance(x, dict)]

    async def append_turn(
        self,
        session_id: str,
        role: str,
        content: str,
    ) -> list[dict[str, Any]]:
        turns = await self.get_turns(session_id)
        turns.append({"role": str(role), "content": str(content)})
        if len(turns) > self._max_turns:
            turns = turns[-self._max_turns :]
        await self._store.put(session_id, _TURNS_KEY, turns)
        return turns

    async def clear(self, session_id: str) -> None:
        await self._store.clear(session_id)
