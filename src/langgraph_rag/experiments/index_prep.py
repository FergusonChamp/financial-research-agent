"""按实验配置准备 chunk + Qdrant collection（可选跳过）。"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from agent_base.llm.providers.qwen import resolve_qwen_api_key
from langgraph_rag.experiments.config import ExperimentConfig
from langgraph_rag.chunking import stamp_chunk_strategy
from langgraph_rag.indexing import EmbeddingIndexer, load_chunks_dir
from langgraph_rag.retrieval.chunkers.base import ChunkerConfig
from langgraph_rag.retrieval.embedding.openai_compatible import OpenAICompatibleEmbedder
from langgraph_rag.retrieval.indexing import (
    DocumentChunkIndexer,
    build_chunker,
    load_processed_documents,
    save_document_chunks,
)
from langgraph_rag.retrieval.vectorstore.qdrant import QdrantVectorStore
from langgraph_rag.runtime.config import RagRuntimeConfig


def collection_exists(store: QdrantVectorStore) -> bool:
    """查询 Qdrant 是否已有同名 collection。"""
    client = store._ensure_client()  # noqa: SLF001 — 实验准备复用内部 client
    if not hasattr(client, "get_collections"):
        return False
    cols = client.get_collections()
    collections = getattr(cols, "collections", cols) or []
    names = {
        str(getattr(item, "name", ""))
        for item in collections
        if getattr(item, "name", None)
    }
    return store.collection in names


def chunk_dir_for_config(config: ExperimentConfig, repo_root: Path) -> Path:
    name = config.collection_name or "exp"
    return repo_root / "data" / "experiment_chunks" / name


def _sync_embed_fn(
    embedder: OpenAICompatibleEmbedder,
    *,
    batch_size: int = 10,
):
    """将异步 Embedder 包装为 semantic chunker 可用的同步 embed_fn。

    每次调用在独立事件循环中新建 httpx 客户端，避免跨 loop 复用。
    """
    api_key = embedder._api_key  # noqa: SLF001
    model = embedder.model_name
    dimension = embedder.dimension
    base_url = embedder._base_url  # noqa: SLF001

    def embed_fn(texts: list[str]) -> list[list[float]]:
        async def _run_all() -> list[list[float]]:
            local = OpenAICompatibleEmbedder(
                api_key=api_key,
                model=model,
                dimension=dimension,
                base_url=base_url,
            )
            try:
                out: list[list[float]] = []
                size = max(1, batch_size)
                for i in range(0, len(texts), size):
                    batch = texts[i : i + size]
                    out.extend(await local.embed(batch))
                return out
            finally:
                await local.aclose()

        try:
            asyncio.get_running_loop()
            in_async = True
        except RuntimeError:
            in_async = False

        if in_async:
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(lambda: asyncio.run(_run_all())).result()
        return asyncio.run(_run_all())

    return embed_fn


async def prepare_index_if_needed(
    config: ExperimentConfig,
    runtime: RagRuntimeConfig,
    *,
    repo_root: Path,
    force_reindex: bool = False,
    batch_size: int = 10,
) -> dict[str, Any]:
    """若 skip_prepare 或 collection 已存在则跳过；否则切块并入库。"""
    if config.skip_prepare:
        return {"status": "skipped", "reason": "skip_prepare"}

    collection = config.collection_name or runtime.qdrant_collection
    store = QdrantVectorStore(
        collection=collection,
        url=runtime.qdrant_url,
        api_key=runtime.qdrant_api_key,
        vector_size=runtime.embedding_dimension,
    )

    if collection_exists(store) and not force_reindex:
        return {
            "status": "skipped",
            "reason": "collection_exists",
            "collection": collection,
        }

    api_key = resolve_qwen_api_key()
    if not api_key:
        raise RuntimeError("准备索引需要 DashScope / Qwen API Key")

    docs_dir = Path(config.processed_docs_dir)
    if not docs_dir.is_absolute():
        docs_dir = repo_root / docs_dir
    documents = load_processed_documents(docs_dir)

    embedder = OpenAICompatibleEmbedder(
        api_key=api_key,
        model=runtime.embedding_model,
        dimension=runtime.embedding_dimension,
        base_url=runtime.embedding_base_url,
    )
    kwargs = config.to_chunker_kwargs()
    chunker_config = ChunkerConfig(**kwargs)
    embed_fn = None
    if config.chunk_strategy.strip().lower().replace("-", "_") == "semantic":
        embed_fn = _sync_embed_fn(embedder)

    chunker = build_chunker(
        config.chunk_strategy,
        chunker_config,
        embed_fn=embed_fn,
    )
    indexer = DocumentChunkIndexer(chunker)
    out_dir = chunk_dir_for_config(config, repo_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    total_chunks = 0
    for doc in documents:
        chunks = stamp_chunk_strategy(
            indexer.index_document(doc),
            config.chunk_strategy,
        )
        save_document_chunks(out_dir / f"{doc.id}_chunks.json", chunks)
        total_chunks += len(chunks)

    if force_reindex or not collection_exists(store):
        store.recreate_collection()

    emb_indexer = EmbeddingIndexer(embedder, store)
    chunks, doc_count = load_chunks_dir(out_dir)
    chunks = stamp_chunk_strategy(chunks, config.chunk_strategy)
    for i in range(0, len(chunks), batch_size):
        await emb_indexer.index_chunks(chunks[i : i + batch_size])

    return {
        "status": "indexed",
        "collection": collection,
        "documents": doc_count,
        "chunks": len(chunks),
        "chunk_dir": str(out_dir),
        "total_chunked": total_chunks,
    }
