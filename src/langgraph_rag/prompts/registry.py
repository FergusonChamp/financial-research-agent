"""加载 RAG 业务 PromptRegistry。"""

from __future__ import annotations

from pathlib import Path

from agent_base.prompt import PromptRegistry, PromptTemplate

_PROMPTS_DIR = Path(__file__).resolve().parent
PROMPT_ID_RAG_ANSWER_SYSTEM = "rag.answer.system"


def load_rag_prompt_registry() -> PromptRegistry:
    """注册业务侧 system prompt（如 rag.answer.system）。"""
    registry = PromptRegistry()
    text = (_PROMPTS_DIR / "rag_answer_system.txt").read_text(encoding="utf-8").strip()
    registry.register(
        PromptTemplate(
            id=PROMPT_ID_RAG_ANSWER_SYSTEM,
            name="RAG 答案生成系统提示",
            template=text,
            variables=[],
        )
    )
    return registry
