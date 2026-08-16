"""ChunkingStrategy：可扩展切块策略命名层（继承 BaseChunker）。"""

from __future__ import annotations

from langgraph_rag.retrieval.chunkers.base import BaseChunker, ChunkerConfig

__all__ = ["ChunkerConfig", "ChunkingStrategy"]


class ChunkingStrategy(BaseChunker):
    """切块策略抽象；与 BaseChunker 同协议，便于 DocumentChunkIndexer 注入。"""
