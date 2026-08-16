"""Context Engineering：多源上下文裁剪与 LLM 消息拼装。

与 RunContext（租户/追踪）分离；不调用 retrieval / memory / tools / LLM。
"""

from agent_base.context.builder import ContextBuilder
from agent_base.context.policy import ContextPolicy, apply_policy
from agent_base.context.schema import ContextItem, ContextItemType

__all__ = [
    "ContextBuilder",
    "ContextItem",
    "ContextItemType",
    "ContextPolicy",
    "apply_policy",
]
