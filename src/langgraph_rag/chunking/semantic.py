"""基于句向量相似度落点的 Semantic 切块。"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence

from langgraph_rag.chunking.base import ChunkerConfig, ChunkingStrategy
from langgraph_rag.retrieval.schema import CHUNKER_SEMANTIC, Chunk, CleanDocument

EmbedFn = Callable[[list[str]], list[list[float]]]

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?。！？\n])\s+")
# DashScope embeddings 单条输入上限 8192；预留余量并覆盖无标点长段落
_MAX_SENTENCE_CHARS = 4000


def split_sentences(
    text: str,
    *,
    max_chars: int = _MAX_SENTENCE_CHARS,
) -> list[str]:
    """简单句子切分（工程向，非 NLP 级）；超长片段再按 max_chars 硬切。"""
    raw = [s.strip() for s in _SENTENCE_SPLIT.split(text) if s and s.strip()]
    if not raw:
        stripped = text.strip()
        raw = [stripped] if stripped else []
    out: list[str] = []
    limit = max(1, max_chars)
    for sent in raw:
        if len(sent) <= limit:
            out.append(sent)
        else:
            out.extend(_split_by_limit(sent, limit))
    return out


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b, strict=True):
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / (math.sqrt(na) * math.sqrt(nb))


class SemanticChunkingStrategy(ChunkingStrategy):
    """sentence → embed → 相邻相似度低于 threshold 处分段 → 限制 chunk_size_limit。"""

    def __init__(
        self,
        config: ChunkerConfig | None = None,
        *,
        embed_fn: EmbedFn | None = None,
    ) -> None:
        self._config = config or ChunkerConfig()
        self._embed_fn = embed_fn
        if not (0.0 < self._config.semantic_threshold <= 1.0):
            raise ValueError("semantic_threshold 须在 (0, 1]")
        if self._config.chunk_size_limit <= 0:
            raise ValueError("chunk_size_limit 必须为正整数")

    def chunk(self, document: CleanDocument) -> list[Chunk]:
        if self._embed_fn is None:
            raise ValueError(
                "SemanticChunkingStrategy 需要 embed_fn；"
                "请通过 create_chunker(..., embed_fn=...) 注入。"
            )
        text = document.content or ""
        sentences = split_sentences(text)
        if not sentences:
            return []

        vectors = self._embed_fn(sentences)
        if len(vectors) != len(sentences):
            raise ValueError(
                f"embed_fn 返回 {len(vectors)} 条向量，期望 {len(sentences)}"
            )

        # 按相似度落点切段
        groups: list[list[str]] = [[sentences[0]]]
        for i in range(1, len(sentences)):
            sim = cosine_similarity(vectors[i - 1], vectors[i])
            if sim < self._config.semantic_threshold:
                groups.append([sentences[i]])
            else:
                groups[-1].append(sentences[i])

        # 合并过长组：按 chunk_size_limit 再切
        source_path = document.metadata.relative_path or document.metadata.source
        chunks: list[Chunk] = []
        index = 0
        cursor = 0
        for group in groups:
            merged = " ".join(group).strip()
            if not merged:
                continue
            for piece in _split_by_limit(merged, self._config.chunk_size_limit):
                start = text.find(piece, cursor)
                if start < 0:
                    start = cursor
                end = start + len(piece)
                chunks.append(
                    Chunk(
                        id=f"{document.id}::semantic::{index:03d}",
                        document_id=document.id,
                        content=piece,
                        chunk_index=index,
                        chunk_size=len(piece),
                        source_path=source_path,
                        section_title=document.metadata.title or None,
                        chunker_type=CHUNKER_SEMANTIC,
                        start_char=start,
                        end_char=end,
                        metadata={"semantic_threshold": self._config.semantic_threshold},
                    )
                )
                index += 1
                cursor = end
        return chunks


def _split_by_limit(text: str, limit: int) -> list[str]:
    if len(text) <= limit:
        return [text]
    out: list[str] = []
    start = 0
    while start < len(text):
        out.append(text[start : start + limit])
        start += limit
    return out
