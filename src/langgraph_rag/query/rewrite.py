"""LLM Query Rewrite；失败回退到 normalize。"""

from __future__ import annotations

from agent_base.llm.router import ModelRouter
from agent_base.llm.types import ChatMessage, Role
from langgraph_rag.query.enhancer import QueryEnhancer

_REWRITE_SYSTEM = (
    "Rewrite the user question into a clear search query for a technical "
    "documentation knowledge base. Output ONLY the rewritten query, no quotes."
)


class LLMQueryRewriter:
    """调用 ModelRouter 重写查询；异常或空结果时 fallback normalize。"""

    def __init__(
        self,
        model_router: ModelRouter | None = None,
        *,
        model_alias: str = "chat.deepseek",
        enabled: bool = True,
    ) -> None:
        self._router = model_router
        self._alias = model_alias
        self._enabled = enabled

    async def rewrite(self, query: str) -> str:
        normalized = QueryEnhancer.normalize(query)
        if not normalized:
            return ""
        if not self._enabled or self._router is None:
            return normalized
        try:
            result = await self._router.achat(
                self._alias,
                [
                    ChatMessage(role=Role.SYSTEM, content=_REWRITE_SYSTEM),
                    ChatMessage(role=Role.USER, content=normalized),
                ],
            )
            text = (result.message.content or "").strip()
            text = text.strip("\"'`")
            return QueryEnhancer.normalize(text) if text else normalized
        except Exception:  # noqa: BLE001 — 展示项目：失败回退
            return normalized
