"""基于上下文支持度的 citation 规则校验（不调用 LLM）。"""

from __future__ import annotations

import re
from typing import Any


def _context_blobs(context_items: list[Any] | None) -> list[str]:
    blobs: list[str] = []
    for item in context_items or []:
        if hasattr(item, "content"):
            text = str(getattr(item, "content", "") or "")
        elif isinstance(item, dict):
            text = str(item.get("content") or "")
        else:
            text = str(item)
        text = text.strip()
        if text:
            blobs.append(text.lower())
    return blobs


def _tokens(text: str) -> list[str]:
    return [
        t
        for t in re.findall(r"[a-z0-9_\u4e00-\u9fff]{2,}", text.lower())
        if t not in {"the", "and", "for", "with", "that", "this", "from"}
    ]


class CitationVerifier:
    """检查 answer 是否能在 context 中找到支持内容。"""

    def verify(
        self,
        answer: str | None,
        context_items: list[Any] | None,
    ) -> dict[str, Any]:
        text = "" if answer is None else str(answer).strip()
        items = list(context_items or [])
        if not text:
            return {
                "verified": False,
                "confidence": 0.0,
                "reason": "empty_answer",
            }
        if not items:
            return {
                "verified": False,
                "confidence": 0.0,
                "reason": "no_context",
            }

        blobs = _context_blobs(items)
        joined = "\n".join(blobs)
        tokens = _tokens(text)
        if not tokens:
            return {
                "verified": False,
                "confidence": 0.1,
                "reason": "no_content_tokens",
            }

        hit = sum(1 for t in tokens if t in joined)
        coverage = hit / len(tokens)

        # 短答案子串命中加分
        snippet = text.lower()[:80]
        if len(snippet) >= 12 and snippet in joined:
            coverage = max(coverage, 0.85)

        verified = coverage >= 0.25
        reason = "supported" if verified else "weak_overlap"
        return {
            "verified": verified,
            "confidence": round(min(1.0, coverage), 3),
            "reason": reason,
        }


class AnswerVerifier:
    """兼容旧接口：委托 CitationVerifier。"""

    def __init__(self) -> None:
        self._inner = CitationVerifier()

    def verify(self, answer: str | None, context_items: list[Any] | None) -> dict[str, Any]:
        out = self._inner.verify(answer, context_items)
        return {
            "verified": out["verified"],
            "reason": out["reason"],
            "confidence": out["confidence"],
        }
