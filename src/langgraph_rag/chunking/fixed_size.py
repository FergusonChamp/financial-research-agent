"""固定窗口切块策略。"""

from __future__ import annotations

from langgraph_rag.chunking.base import ChunkerConfig, ChunkingStrategy
from langgraph_rag.retrieval.schema import CHUNKER_FIXED, Chunk, CleanDocument


class FixedSizeChunkingStrategy(ChunkingStrategy):
    """按 chunk_size / overlap 滑窗切分全文。"""

    def __init__(self, config: ChunkerConfig | None = None) -> None:
        self._config = config or ChunkerConfig()
        if self._config.chunk_size <= 0:
            raise ValueError("chunk_size 必须为正整数")
        if not (0 <= self._config.chunk_overlap < self._config.chunk_size):
            raise ValueError("chunk_overlap 须满足 0 <= overlap < chunk_size")

    def chunk(self, document: CleanDocument) -> list[Chunk]:
        text = document.content or ""
        if not text.strip():
            return []

        source_path = document.metadata.relative_path or document.metadata.source
        size = self._config.chunk_size
        overlap = self._config.chunk_overlap
        step = size - overlap

        chunks: list[Chunk] = []
        index = 0
        start = 0
        n = len(text)
        while start < n:
            end = min(start + size, n)
            content = text[start:end]
            if content.strip():
                chunks.append(
                    Chunk(
                        id=f"{document.id}::fixed::{index:03d}",
                        document_id=document.id,
                        content=content,
                        chunk_index=index,
                        chunk_size=len(content),
                        source_path=source_path,
                        section_title=document.metadata.title or None,
                        chunker_type=CHUNKER_FIXED,
                        start_char=start,
                        end_char=end,
                        metadata={},
                    )
                )
                index += 1
            if end >= n:
                break
            start += step
        return chunks
