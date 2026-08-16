"""ContextBuilder：将 ContextItem 列表拼装为框架中立的 LLM messages。

输出 list[dict]（role/content），不依赖 llm.types.ChatMessage，
避免 context → llm 硬耦合；业务侧可自行适配。
"""

from __future__ import annotations

from agent_base.context.policy import ContextPolicy, apply_policy
from agent_base.context.schema import ContextItem, ContextItemType

# type → role；检索/记忆等进 system 并加标签，避免多源糊成一团
_ROLE_MAP: dict[str, str] = {
    ContextItemType.SYSTEM.value: "system",
    ContextItemType.USER.value: "user",
    ContextItemType.RETRIEVAL.value: "system",
    ContextItemType.MEMORY.value: "system",
    ContextItemType.TOOL.value: "system",
    ContextItemType.STATE.value: "system",
}

_CONTENT_PREFIX: dict[str, str] = {
    ContextItemType.RETRIEVAL.value: "[retrieval]\n",
    ContextItemType.MEMORY.value: "[memory]\n",
    ContextItemType.TOOL.value: "[tool]\n",
    ContextItemType.STATE.value: "[state]\n",
}


class ContextBuilder:
    """多源上下文 → LLM messages 的拼装器（纯函数式，不调用检索/LLM）。"""

    def __init__(self, policy: ContextPolicy | None = None) -> None:
        self._policy = policy or ContextPolicy()

    def build(self, items: list[ContextItem]) -> list[dict[str, str]]:
        """应用策略后映射为 [{"role","content"}, ...]。"""
        prepared = apply_policy(items, self._policy)
        messages: list[dict[str, str]] = []
        for it in prepared:
            role = _ROLE_MAP.get(it.type, "system")
            prefix = _CONTENT_PREFIX.get(it.type, "")
            messages.append({"role": role, "content": f"{prefix}{it.content}"})
        return messages
