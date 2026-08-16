"""将 NodePromptBinding 经 PromptRegistry 渲染为 ContextItem(system)。

本模块依赖 prompt 与 context；二者互不依赖。
"""

from __future__ import annotations

from agent_base.context import ContextItem, ContextItemType
from agent_base.prompt import PromptRegistry
from agent_base.prompt_injection.binding import NodePromptBinding


class PromptInjector:
    """节点级 system prompt 注入：Registry 渲染 → ContextItem。"""

    def __init__(self, registry: PromptRegistry) -> None:
        self._registry = registry

    def inject(self, binding: NodePromptBinding) -> ContextItem:
        """按绑定渲染 prompt，并包装为 type=SYSTEM 的 ContextItem。"""
        rendered = self._registry.render(binding.prompt_id, binding.variables)
        return ContextItem(
            id=f"{binding.node_id}:{binding.prompt_id}",
            type=ContextItemType.SYSTEM,
            content=rendered,
            priority=binding.priority,
            metadata={
                "node_id": binding.node_id,
                "prompt_id": binding.prompt_id,
            },
        )
