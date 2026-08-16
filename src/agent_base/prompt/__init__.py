"""提示词管理：模板、版本与注册表。"""

from agent_base.prompt.registry import PromptRegistry
from agent_base.prompt.template import PromptTemplate
from agent_base.prompt.version import PromptVersion

__all__ = [
    "PromptRegistry",
    "PromptTemplate",
    "PromptVersion",
]
