"""RAG 业务提示词资产。"""

from langgraph_rag.prompts.registry import (
    PROMPT_ID_RAG_ANSWER_SYSTEM,
    load_rag_prompt_registry,
)

__all__ = [
    "PROMPT_ID_RAG_ANSWER_SYSTEM",
    "load_rag_prompt_registry",
]
