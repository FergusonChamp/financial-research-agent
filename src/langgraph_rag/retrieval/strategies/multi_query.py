"""Multi-query 检索：规则扩展 query，多路检索合并去重按 score 排序。"""

from __future__ import annotations

import re
from typing import Any

from langgraph_rag.retrieval.strategies.base import RetrievalStrategy
from langgraph_rag.retrieval.vectorstore.schema import VectorSearchResult

_STOP = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "what",
        "how",
        "why",
        "when",
        "where",
        "who",
        "which",
        "in",
        "on",
        "of",
        "for",
        "to",
        "and",
        "or",
        "with",
        "does",
        "do",
        "did",
    }
)


def expand_queries_rule_based(query: str) -> list[str]:
    """规范化 + 规则扩展（不调用 LLM）。"""
    raw = (query or "").strip()
    if not raw:
        return []
    # 去多余空白与尾部标点
    normalized = re.sub(r"\s+", " ", raw).strip()
    normalized = normalized.rstrip("？?！!。.")
    variants = [normalized]

    # 去疑问前缀
    stripped = re.sub(
        r"^(what|how|why|when|where|who|which|explain|describe)\s+(is|are|was|were|does|do|did)?\s*",
        "",
        normalized,
        flags=re.IGNORECASE,
    ).strip(" ?")
    if stripped and stripped.lower() != normalized.lower():
        variants.append(stripped)

    tokens = [
        t
        for t in re.findall(r"[A-Za-z0-9_\u4e00-\u9fff]+", normalized)
        if t.lower() not in _STOP and len(t) > 1
    ]
    if len(tokens) >= 2:
        variants.append(" ".join(tokens[:4]))
    if tokens:
        # 概念短查询：最后一个实词 + "concept"
        variants.append(f"{tokens[-1]} concept")

    # 去重保序
    out: list[str] = []
    seen: set[str] = set()
    for v in variants:
        key = v.lower()
        if not v or key in seen:
            continue
        seen.add(key)
        out.append(v)
    return out


class MultiQueryRetrievalStrategy(RetrievalStrategy):
    """对每条扩展 query 检索，按 chunk_id 去重，按 score 降序截断。"""

    def __init__(self, inner: RetrievalStrategy) -> None:
        self._inner = inner

    @property
    def name(self) -> str:
        return "multi_query"

    async def retrieve(
        self,
        queries: list[str],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[VectorSearchResult]:
        seed = ""
        for q in queries:
            if q and str(q).strip():
                seed = str(q).strip()
                break
        expanded = expand_queries_rule_based(seed)
        if not expanded:
            raise ValueError("检索 queries 不能为空")

        best: dict[str, VectorSearchResult] = {}
        per_k = max(top_k, 5)
        for q in expanded:
            hits = await self._inner.retrieve([q], top_k=per_k, filters=filters)
            for hit in hits:
                prev = best.get(hit.chunk_id)
                if prev is None or float(hit.score) > float(prev.score):
                    best[hit.chunk_id] = hit

        ranked = sorted(best.values(), key=lambda r: float(r.score), reverse=True)
        return ranked[:top_k]
