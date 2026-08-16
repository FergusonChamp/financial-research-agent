"""统一 chunk strategy 选择入口（不修改各策略实现）。"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from langgraph_rag.chunking.base import ChunkerConfig, ChunkingStrategy
from langgraph_rag.chunking.factory import create_chunker
from langgraph_rag.chunking.semantic import EmbedFn

if TYPE_CHECKING:
    from langgraph_rag.retrieval.schema import Chunk

# / 生产默认暴露的三种策略
SELECTABLE_CHUNK_STRATEGIES = ("recursive", "semantic", "parent_child")


def normalize_chunk_strategy(name: str | None) -> str:
    key = (name or "recursive").strip().lower().replace("-", "_")
    if key not in SELECTABLE_CHUNK_STRATEGIES:
        raise ValueError(
            f"chunk strategy 须为 {'|'.join(SELECTABLE_CHUNK_STRATEGIES)}；"
            f"收到 {name!r}"
        )
    return key


def select_chunk_strategy(
    name: str,
    config: ChunkerConfig | None = None,
    *,
    embed_fn: EmbedFn | Callable[[list[str]], list[list[float]]] | None = None,
) -> ChunkingStrategy:
    """选择并创建 recursive|semantic|parent_child；复用 create_chunker。"""
    key = normalize_chunk_strategy(name)
    return create_chunker(key, config, embed_fn=embed_fn)


def stamp_chunk_strategy(chunks: list[Chunk], strategy: str) -> list[Chunk]:
    """在 chunk.metadata 写入 chunk_strategy（不改切块算法）。"""
    key = (strategy or "recursive").strip().lower().replace("-", "_")
    if not key:
        key = "recursive"
    out: list[Chunk] = []
    for chunk in chunks:
        meta = dict(chunk.metadata or {})
        meta["chunk_strategy"] = key
        out.append(chunk.model_copy(update={"metadata": meta}))
    return out
