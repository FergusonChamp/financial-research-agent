"""进程内简易 BM25 索引（无 Elasticsearch / rank_bm25 依赖）。"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

_TOKEN_RE = re.compile(r"[a-z0-9_\u4e00-\u9fff]+", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text or "") if len(t) > 1]


@dataclass
class BM25Document:
    chunk_id: str
    content: str
    metadata: dict[str, Any]


class BM25Index:
    """Okapi BM25（k1=1.5, b=0.75）。"""

    def __init__(
        self,
        documents: list[BM25Document],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.k1 = k1
        self.b = b
        self._docs = list(documents)
        self._tokens: list[list[str]] = [tokenize(d.content) for d in self._docs]
        self._N = len(self._docs)
        self._avgdl = (
            sum(len(t) for t in self._tokens) / self._N if self._N else 0.0
        )
        self._df: dict[str, int] = {}
        for toks in self._tokens:
            for term in set(toks):
                self._df[term] = self._df.get(term, 0) + 1

    @property
    def size(self) -> int:
        return self._N

    def search(self, query: str, top_k: int = 5) -> list[tuple[BM25Document, float]]:
        q_terms = tokenize(query)
        if not q_terms or self._N == 0:
            return []
        scores: list[tuple[int, float]] = []
        for i, toks in enumerate(self._tokens):
            score = self._score_doc(q_terms, toks)
            if score > 0:
                scores.append((i, score))
        scores.sort(key=lambda x: x[1], reverse=True)
        out: list[tuple[BM25Document, float]] = []
        for idx, score in scores[: max(0, top_k)]:
            out.append((self._docs[idx], float(score)))
        return out

    def _score_doc(self, q_terms: list[str], doc_tokens: list[str]) -> float:
        if not doc_tokens:
            return 0.0
        tf_map: dict[str, int] = {}
        for t in doc_tokens:
            tf_map[t] = tf_map.get(t, 0) + 1
        dl = len(doc_tokens)
        score = 0.0
        for term in q_terms:
            tf = tf_map.get(term, 0)
            if tf <= 0:
                continue
            df = self._df.get(term, 0)
            idf = math.log(1.0 + (self._N - df + 0.5) / (df + 0.5))
            denom = tf + self.k1 * (1.0 - self.b + self.b * dl / (self._avgdl or 1.0))
            score += idf * (tf * (self.k1 + 1.0) / denom)
        return score


def documents_from_chunks(chunks: list[Any]) -> list[BM25Document]:
    """Chunk / dict → BM25Document。"""
    docs: list[BM25Document] = []
    for chunk in chunks:
        if hasattr(chunk, "id"):
            cid = str(chunk.id)
            content = str(getattr(chunk, "content", "") or "")
            meta = dict(getattr(chunk, "metadata", None) or {})
            meta.setdefault("source_path", getattr(chunk, "source_path", ""))
            meta.setdefault("section_title", getattr(chunk, "section_title", None))
        elif isinstance(chunk, dict):
            cid = str(chunk.get("id") or chunk.get("chunk_id") or "")
            content = str(chunk.get("content") or "")
            meta = dict(chunk.get("metadata") or {})
        else:
            continue
        if not cid or not content.strip():
            continue
        docs.append(BM25Document(chunk_id=cid, content=content, metadata=meta))
    return docs
