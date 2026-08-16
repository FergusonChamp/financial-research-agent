"""Upload / Prepare indexes 共用的切分参数，避免 collection 名与实际切块不一致。"""

from __future__ import annotations

from typing import Any

from langgraph_rag.experiments.config import ExperimentConfig, derive_collection_name
from langgraph_rag.retrieval.chunkers.base import ChunkerConfig

# 与 Stage A / prepare_indexes 保持一致
INDEX_CHUNK_SIZE = 800
INDEX_CHUNK_OVERLAP = 100
INDEX_SEMANTIC_THRESHOLD = 0.8
INDEX_PARENT_SIZE = 2000
INDEX_CHILD_SIZE = 500
INDEX_CHILD_OVERLAP = 50

INDEX_CHUNK_COLLECTIONS: dict[str, str] = {
    "recursive": derive_collection_name(
        "recursive", INDEX_CHUNK_SIZE, INDEX_CHUNK_OVERLAP
    ),
    "semantic": derive_collection_name(
        "semantic",
        INDEX_CHUNK_SIZE,
        INDEX_CHUNK_OVERLAP,
        semantic_threshold=INDEX_SEMANTIC_THRESHOLD,
    ),
    "parent_child": derive_collection_name(
        "parent_child",
        INDEX_CHUNK_SIZE,
        INDEX_CHUNK_OVERLAP,
        parent_size=INDEX_PARENT_SIZE,
        child_size=INDEX_CHILD_SIZE,
    ),
}


def experiment_config_for_strategy(
    strategy: str,
    *,
    experiment_id: str | None = None,
) -> ExperimentConfig:
    """构造与预建 collection 一致的 ExperimentConfig。"""
    key = strategy.strip().lower().replace("-", "_")
    kwargs: dict[str, Any] = {
        "experiment_id": experiment_id or f"index_{key}",
        "chunk_strategy": key,
        "chunk_size": INDEX_CHUNK_SIZE,
        "chunk_overlap": INDEX_CHUNK_OVERLAP,
        "collection_name": INDEX_CHUNK_COLLECTIONS[key],
    }
    if key == "semantic":
        kwargs["semantic_threshold"] = INDEX_SEMANTIC_THRESHOLD
    if key == "parent_child":
        kwargs.update(
            {
                "parent_size": INDEX_PARENT_SIZE,
                "child_size": INDEX_CHILD_SIZE,
                "child_overlap": INDEX_CHILD_OVERLAP,
                "expand_parent_context": True,
            }
        )
    return ExperimentConfig(**kwargs)


def chunker_config_for_strategy(strategy: str) -> ChunkerConfig:
    """返回与 collection 命名参数一致的 ChunkerConfig。"""
    return ChunkerConfig(
        **experiment_config_for_strategy(strategy).to_chunker_kwargs()
    )
