"""Query Decomposition：复杂问句拆成子查询；简单问句跳过。"""

from __future__ import annotations

import re

from agent_base.llm.router import ModelRouter
from agent_base.llm.types import ChatMessage, Role
from langgraph_rag.query.enhancer import QueryEnhancer

_COMPLEX_HINTS = re.compile(
    r"\b(and|also|both|compare|difference|vs\.?|versus|how does .+ relate|"
    r"以及|并且|同时|对比|分别|区别)\b",
    re.IGNORECASE,
)

_DECOMPOSE_SYSTEM = (
    "Split the user question into 2-4 short independent search sub-questions. "
    "Output one sub-question per line. No numbering, no extra text."
)


def looks_complex(query: str) -> bool:
    text = (query or "").strip()
    if len(text) < 40 and " and " not in text.lower():
        return False
    if _COMPLEX_HINTS.search(text):
        return True
    if text.count("?") + text.count("？") >= 2:
        return True
    return len(text) >= 80


class QueryDecomposer:
    """规则判定 + LLM 拆分；失败则返回单查询。"""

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

    async def decompose(self, query: str) -> list[str]:
        normalized = QueryEnhancer.normalize(query)
        if not normalized:
            return []
        if not self._enabled or self._router is None or not looks_complex(normalized):
            return [normalized]
        try:
            result = await self._router.achat(
                self._alias,
                [
                    ChatMessage(role=Role.SYSTEM, content=_DECOMPOSE_SYSTEM),
                    ChatMessage(role=Role.USER, content=normalized),
                ],
            )
            raw = (result.message.content or "").strip()
            lines = [
                QueryEnhancer.normalize(re.sub(r"^[\d\.\-\*\)]+\s*", "", ln))
                for ln in raw.splitlines()
                if ln.strip()
            ]
            lines = [ln for ln in lines if ln]
            if len(lines) >= 2:
                # 保留原问句在首位，便于 dense 主路
                out = [normalized]
                for ln in lines:
                    if ln.lower() not in {x.lower() for x in out}:
                        out.append(ln)
                return out[:5]
        except Exception:  # noqa: BLE001
            pass
        return [normalized]
