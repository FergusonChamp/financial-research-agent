"""可选 LLM Judge（默认关闭）。"""

from __future__ import annotations

import json
import os
import re
from typing import Any

from agent_base.llm.router import ModelRouter
from agent_base.llm.types import ChatMessage, Role


def llm_judge_enabled() -> bool:
    return os.getenv("RAG_ENABLE_LLM_JUDGE", "false").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


_JUDGE_SYSTEM = (
    "You are a strict RAG answer judge. "
    "Score correctness, completeness, and groundedness from 1 to 5. "
    "Return ONLY a JSON object with keys: "
    "correctness, completeness, groundedness, reason."
)


class LLMJudge:
    """可选评判器；不替代 deterministic metrics。"""

    def __init__(
        self,
        model_router: ModelRouter,
        *,
        model_alias: str = "chat.deepseek",
    ) -> None:
        self._router = model_router
        self._alias = model_alias

    async def evaluate(
        self,
        question: str,
        answer: str,
        reference_answer: str,
    ) -> dict[str, Any]:
        prompt = (
            f"Question:\n{question}\n\n"
            f"Reference:\n{reference_answer}\n\n"
            f"Answer:\n{answer}\n"
        )
        result = await self._router.achat(
            self._alias,
            [
                ChatMessage(role=Role.SYSTEM, content=_JUDGE_SYSTEM),
                ChatMessage(role=Role.USER, content=prompt),
            ],
        )
        text = (result.message.content or "").strip()
        return self._parse(text)

    @staticmethod
    def _parse(text: str) -> dict[str, Any]:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise ValueError(f"Judge 输出非 JSON: {text[:200]}")
        data = json.loads(match.group(0))
        grounded = data.get("groundedness", data.get("faithfulness", 0))
        return {
            "correctness": float(data.get("correctness", 0)),
            "completeness": float(data.get("completeness", 0)),
            "groundedness": float(grounded),
            "reason": str(data.get("reason", "")),
        }
