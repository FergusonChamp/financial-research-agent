"""探测 Qdrant collection 就绪状态。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langgraph_rag.runtime.config import RagRuntimeConfig
from rag_app.config import (
    CHUNK_STRATEGIES,
    DEFAULT_CHUNK_COLLECTIONS,
    PREPARE_INDEXES_HINT,
    AppState,
    env_fallback_collection,
    get_app_state,
    resolve_collection_for_strategy,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _bm25_corpus_info(collection: str) -> dict[str, Any]:
    root = _REPO_ROOT / "data" / "experiment_chunks" / collection
    fallback = _REPO_ROOT / "data" / "chunks"
    chosen = root if root.is_dir() else fallback
    count = 0
    if chosen.is_dir():
        count = sum(1 for p in chosen.glob("*.json") if p.is_file())
    return {
        "path": str(chosen),
        "ready": chosen.is_dir() and count > 0,
        "json_files": count,
    }


def _point_count(client: Any, collection: str) -> int | None:
    try:
        if hasattr(client, "count"):
            result = client.count(collection_name=collection, exact=False)
            return int(getattr(result, "count", result))
        if hasattr(client, "get_collection"):
            info = client.get_collection(collection_name=collection)
            points = getattr(info, "points_count", None)
            if points is None and hasattr(info, "points"):
                points = info.points
            return int(points) if points is not None else None
    except Exception:  # noqa: BLE001
        return None
    return None


def _available_chunk_strategies(
    client: Any | None,
    names: set[str],
    *,
    fallback: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for strategy in CHUNK_STRATEGIES:
        collection, ready = resolve_collection_for_strategy(
            strategy, names, fallback=fallback
        )
        preferred = DEFAULT_CHUNK_COLLECTIONS[strategy]
        chunks = (
            _point_count(client, collection) if client is not None and ready else None
        )
        rows.append(
            {
                "id": strategy,
                "collection": collection,
                "preferred_collection": preferred,
                "ready": ready,
                "chunks": chunks,
                "fallback": collection != preferred,
            }
        )
    return rows


def build_status_payload(
    state: AppState | None = None,
    *,
    runtime: RagRuntimeConfig | None = None,
    client: Any | None = None,
) -> dict[str, Any]:
    """构造 /api/status 响应。"""
    app = state or get_app_state()
    cfg = runtime or RagRuntimeConfig.from_env()
    fallback = env_fallback_collection(cfg)

    ready = False
    message: str | None = None
    chunks = app.chunk_count
    documents = app.document_count
    names: set[str] = set()
    qdrant_client = client

    try:
        if qdrant_client is None:
            from qdrant_client import QdrantClient

            qdrant_client = QdrantClient(
                url=cfg.qdrant_url,
                api_key=cfg.qdrant_api_key,
                check_compatibility=False,
            )
        from rag_app.config import probe_collection_names

        names = probe_collection_names(runtime=cfg, client=qdrant_client)
    except Exception as exc:  # noqa: BLE001
        ready = False
        message = (
            f"Qdrant unavailable ({cfg.qdrant_url}): {exc}. "
            "Run: docker compose up -d qdrant"
        )
        qdrant_client = None

    collection = app.ensure_default_collection(
        names=names, runtime=cfg, client=qdrant_client, refresh=True
    )
    available = _available_chunk_strategies(
        qdrant_client, names, fallback=fallback
    )

    bm25_corpus = _bm25_corpus_info(collection)
    if message is None:
        _, coll_ready = resolve_collection_for_strategy(
            app.chunk_strategy, names, fallback=fallback
        )
        if coll_ready:
            ready = True
            if chunks is None and qdrant_client is not None:
                chunks = _point_count(qdrant_client, collection)
            if app.retrieval_strategy in {"bm25", "hybrid"} and not bm25_corpus["ready"]:
                message = (
                    f"{app.retrieval_strategy} needs local chunks at "
                    f"{bm25_corpus['path']}. Run: {PREPARE_INDEXES_HINT} "
                    "or upload a document on Knowledge."
                )
        else:
            message = (
                f"Collection for {app.chunk_strategy!r} not found "
                f"(need {DEFAULT_CHUNK_COLLECTIONS.get(app.chunk_strategy)!r}"
                f" or fallback {fallback!r}). "
                f"Run: docker compose up -d qdrant && {PREPARE_INDEXES_HINT}"
            )

    return {
        "ready": ready,
        "collection": collection,
        "active_collection": collection,
        "documents": documents,
        "chunks": chunks,
        "chunk_strategy": app.chunk_strategy,
        "retrieval_strategy": app.retrieval_strategy,
        "reranker": getattr(app, "reranker", "passthrough"),
        "top_k": app.top_k,
        "expand_parent_context": app.expand_parent_context,
        "temperature": app.temperature if app.temperature is not None else cfg.temperature,
        "max_context_length": (
            app.max_context_length
            if app.max_context_length is not None
            else cfg.max_context_length
        ),
        "source": "default",
        "available_chunk_strategies": available,
        "bm25_corpus": bm25_corpus,
        "fallback_collection": fallback,
        "message": message,
        "product": "LangGraph RAG",
    }
