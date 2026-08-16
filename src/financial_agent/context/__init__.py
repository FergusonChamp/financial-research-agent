"""Policy-Driven Context Engineering。"""

from financial_agent.context.contracts import (
    ContextBuildResult,
    ContextSource,
    ContextSpec,
    NodeContextPolicy,
)
from financial_agent.context.engine import (
    ContextBuilderEngine,
    create_default_context_engine,
    serialize_context_items,
)
from financial_agent.context.node_policies import NODE_CONTEXT_POLICIES

# 兼容原依赖注入名称；唯一实现仍为 ContextBuilderEngine。
FinancialContextAssembler = ContextBuilderEngine
context_to_prompt_text = serialize_context_items

__all__ = [
    "ContextBuildResult",
    "ContextBuilderEngine",
    "ContextSource",
    "ContextSpec",
    "FinancialContextAssembler",
    "NODE_CONTEXT_POLICIES",
    "NodeContextPolicy",
    "context_to_prompt_text",
    "create_default_context_engine",
    "serialize_context_items",
]
