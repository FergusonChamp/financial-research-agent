"""规则版 RAG Router：决定是否需要知识库检索。"""

from __future__ import annotations

import re

# 闲聊 / 问候（整句或短句匹配）
_GREETING_PATTERNS = (
    r"^hi+\b",
    r"^hello\b",
    r"^hey\b",
    r"^你好",
    r"^您好",
    r"^嗨",
    r"^哈喽",
    r"^thanks?\b",
    r"^thank you\b",
    r"^谢谢",
    r"^ok$",
    r"^okay$",
    r"^好的?$",
    r"^bye\b",
    r"^goodbye\b",
    r"^再见",
    r"^how are you\b",
    r"^what's up\b",
    r"^good morning\b",
    r"^good (afternoon|evening|night)\b",
)

_GREETING_RE = re.compile("|".join(_GREETING_PATTERNS), re.IGNORECASE)
_PERSONAL_MEMORY_RE = re.compile(
    r"^(?:my name is|i am |i prefer |remember that |"
    r"what(?:'s| is) my name|what do i prefer|do you remember|"
    r"我叫|我的名字是|我喜欢|记住|还记得)",
    re.IGNORECASE,
)


class RAGRouter:
    """v1：规则路由，不调用 LLM。"""

    def route(self, query: str) -> dict[str, str | bool]:
        text = (query or "").strip()
        if not text:
            return {"need_rag": False, "reason": "empty_query"}
        if _PERSONAL_MEMORY_RE.search(text):
            return {"need_rag": False, "reason": "personal_memory_or_preference"}
        if _GREETING_RE.search(text) and len(text) < 40:
            return {"need_rag": False, "reason": "greeting_or_chitchat"}
        return {"need_rag": True, "reason": "default_knowledge_query"}
