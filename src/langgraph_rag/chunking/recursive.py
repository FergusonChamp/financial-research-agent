"""Recursive 策略适配器：委托现有 RecursiveChunker。"""

from __future__ import annotations

from langgraph_rag.chunking.base import ChunkerConfig, ChunkingStrategy
from langgraph_rag.retrieval.chunkers.recursive import RecursiveChunker
from langgraph_rag.retrieval.schema import Chunk, CleanDocument


class RecursiveChunkingStrategy(ChunkingStrategy):
    """包装 RecursiveChunker，保持行为一致。"""

    def __init__(self, config: ChunkerConfig | None = None) -> None:
        self._inner = RecursiveChunker(config)

    def chunk(self, document: CleanDocument) -> list[Chunk]:
        return self._inner.chunk(document)
