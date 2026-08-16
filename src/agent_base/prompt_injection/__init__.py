"""节点 Prompt 注入桥接：PromptRegistry → ContextItem(system)。"""

from agent_base.prompt_injection.binding import NodePromptBinding
from agent_base.prompt_injection.injector import PromptInjector

__all__ = [
    "NodePromptBinding",
    "PromptInjector",
]
