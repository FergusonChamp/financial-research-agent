"""金融检索薄适配器：将命中映射为 Evidence。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol
from uuid import uuid4

from financial_agent.evidence.schemas import Evidence


def expand_text_for_bm25(text: str) -> str:
    """原文 + 中文 bigram，适配 BM25 分词。"""
    chars = [c for c in (text or "") if "\u4e00" <= c <= "\u9fff"]
    if len(chars) < 2:
        return text
    bigrams = " ".join("".join(chars[i : i + 2]) for i in range(len(chars) - 1))
    return f"{text} {bigrams}".strip()


class RetrievalBackend(Protocol):
    async def retrieve(
        self,
        queries: list[str],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[Any]:
        ...


@dataclass
class InMemoryHit:
    chunk_id: str
    score: float
    content: str
    metadata: dict[str, Any]


class InMemoryFinancialBackend:
    """?unit test（backend_kind=inmemory_test_only）。"""

    def __init__(self, documents: list[dict[str, Any]] | None = None) -> None:
        self.documents = documents or []

    async def retrieve(
        self,
        queries: list[str],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[InMemoryHit]:
        filters = filters or {}
        company = filters.get("company")
        ticker = filters.get("ticker")
        doc_types = filters.get("document_type")
        if isinstance(doc_types, str):
            doc_types = [doc_types]
        query_text = " ".join(queries).lower()
        hits: list[InMemoryHit] = []
        for doc in self.documents:
            aliases = set(doc.get("aliases") or [])
            if company and doc.get("company") != company and company not in aliases:
                continue
            if ticker and str(doc.get("ticker") or "") not in {str(ticker), *aliases}:
                if company and doc.get("company") == company:
                    pass
                else:
                    continue
            if doc_types and doc.get("document_type") not in doc_types:
                continue
            content = str(doc.get("content") or "")
            score = 0.5
            if any(token and token in content.lower() for token in query_text.split()):
                score += 0.3
            if company and company in content:
                score += 0.2
            hits.append(
                InMemoryHit(
                    chunk_id=str(doc.get("chunk_id") or uuid4().hex),
                    score=score,
                    content=content,
                    metadata={
                        "source": doc.get("source", "fixture"),
                        "document": doc.get("document", "unknown"),
                        "page": doc.get("page"),
                        "date": doc.get("date"),
                        "period": doc.get("period"),
                        "company": doc.get("company"),
                        "ticker": doc.get("ticker"),
                        "document_type": doc.get("document_type"),
                        "original_content": content,
                        "url": doc.get("url"),
                    },
                )
            )
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]


class LangGraphRagBackend:
    """包装 langgraph_rag RetrievalStrategy。"""

    def __init__(self, strategy: Any) -> None:
        self.strategy = strategy

    async def retrieve(
        self,
        queries: list[str],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[Any]:
        fetch_k = max(top_k * 8, top_k) if filters else top_k
        expanded_queries = [expand_text_for_bm25(q) for q in queries]
        return await self.strategy.retrieve(expanded_queries, fetch_k, filters=None)


def hit_to_evidence(hit: Any) -> Evidence:
    if hasattr(hit, "model_dump"):
        payload = hit.model_dump()
    elif isinstance(hit, dict):
        payload = hit
    else:
        payload = {
            "chunk_id": getattr(hit, "chunk_id", uuid4().hex),
            "score": getattr(hit, "score", None),
            "content": getattr(hit, "content", ""),
            "metadata": getattr(hit, "metadata", {}) or {},
        }
    meta = dict(payload.get("metadata") or {})
    content = (
        meta.get("original_content")
        or payload.get("content")
        or meta.get("content")
        or ""
    )
    return Evidence(
        id=str(payload.get("chunk_id") or f"ev_{uuid4().hex[:10]}"),
        source=str(meta.get("source") or meta.get("source_path") or "unknown"),
        document=str(meta.get("document") or meta.get("source_path") or "unknown"),
        page=meta.get("page"),
        date=meta.get("date") or meta.get("published_at"),
        period=meta.get("period") or meta.get("period_end"),
        content=str(content),
        metadata=meta,
        score=payload.get("score"),
    )


def _norm_ticker(value: Any) -> str:
    text = str(value or "").strip().upper()
    if "." in text:
        text = text.split(".", 1)[0]
    return text


_QUAL_TOPICS = frozenset(
    {"risk", "competition", "business_quality", "policy", "disclosure"}
)
_QUAL_PROVIDERS = frozenset({"tavily", "peer_universe", "cninfo", "disclosure"})


def _match_filters(evidence: Evidence, filters: dict[str, Any] | None) -> bool:
    if not filters:
        return True
    meta = evidence.metadata or {}
    company = filters.get("company")
    if company and meta.get("company") and meta.get("company") != company:
        return False
    ticker = _norm_ticker(filters.get("ticker"))
    meta_ticker = _norm_ticker(meta.get("ticker"))
    if ticker and meta_ticker and meta_ticker != ticker:
        return False
    doc_types = filters.get("document_type")
    if isinstance(doc_types, str):
        doc_types = [doc_types]
    if doc_types and meta.get("document_type") not in doc_types:
        # 与 ashare_runtime 对齐：定性 topic / 定性 provider 的 research 证据放行
        topic = str(filters.get("topic") or "")
        provider = str(meta.get("provider") or "")
        meta_topic = str(meta.get("topic") or "")
        allow_research = meta.get("document_type") == "research" and (
            topic in _QUAL_TOPICS
            or meta_topic in _QUAL_TOPICS
            or provider in _QUAL_PROVIDERS
        )
        if not allow_research:
            return False
    return True


class FinancialRetriever:
    """金融检索入口。"""

    def __init__(
        self,
        backend: RetrievalBackend | None = None,
        *,
        backend_kind: str = "unknown",
        strategy_name: str | None = None,
    ) -> None:
        self.backend = backend or InMemoryFinancialBackend(documents=[])
        self.backend_kind = backend_kind
        if backend is None and backend_kind == "unknown":
            self.backend_kind = "inmemory_test_only"
        self.strategy_name = strategy_name

    @property
    def is_inmemory(self) -> bool:
        return "inmemory" in (self.backend_kind or "")

    async def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[Evidence]:
        hits = await self.backend.retrieve(
            [query], top_k=max(top_k * 4, top_k), filters=filters
        )
        evidence = [hit_to_evidence(h) for h in hits]
        evidence = [e for e in evidence if _match_filters(e, filters)]
        return evidence[:top_k]
