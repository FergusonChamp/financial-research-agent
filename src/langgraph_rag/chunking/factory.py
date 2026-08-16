"""按名称创建 ChunkingStrategy。"""

from __future__ import annotations

from collections.abc import Callable

from langgraph_rag.chunking.base import ChunkerConfig, ChunkingStrategy
from langgraph_rag.chunking.fixed_size import FixedSizeChunkingStrategy
from langgraph_rag.chunking.markdown import MarkdownHeaderChunkingStrategy
from langgraph_rag.chunking.parent_child import ParentChildChunkingStrategy
from langgraph_rag.chunking.recursive import RecursiveChunkingStrategy
from langgraph_rag.chunking.semantic import EmbedFn, SemanticChunkingStrategy

STRATEGY_NAMES = ("recursive", "fixed", "markdown", "semantic", "parent_child")


def create_chunker(
    strategy_name: str,
    config: ChunkerConfig | None = None,
    *,
    embed_fn: EmbedFn | Callable[[list[str]], list[list[float]]] | None = None,
) -> ChunkingStrategy:
    """创建切块策略；未知名称抛 ValueError。semantic 可注入 embed_fn。"""
    key = strategy_name.strip().lower().replace("-", "_")
    cfg = config or ChunkerConfig()
    if key == "recursive":
        return RecursiveChunkingStrategy(cfg)
    if key == "fixed":
        return FixedSizeChunkingStrategy(cfg)
    if key == "markdown":
        return MarkdownHeaderChunkingStrategy(cfg)
    if key == "semantic":
        return SemanticChunkingStrategy(cfg, embed_fn=embed_fn)
    if key == "parent_child":
        return ParentChildChunkingStrategy(cfg)
    available = ", ".join(STRATEGY_NAMES)
    raise ValueError(f"未知 chunking strategy: {strategy_name!r}；可用: {available}")
