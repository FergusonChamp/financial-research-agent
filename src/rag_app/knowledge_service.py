"""最小 Knowledge 入库：md/txt → clean → 三策略 chunk → upsert（不重建整库）。"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from agent_base.llm.providers.qwen import resolve_qwen_api_key
from langgraph_rag.chunking import (
    SELECTABLE_CHUNK_STRATEGIES,
    select_chunk_strategy,
    stamp_chunk_strategy,
)
from langgraph_rag.experiments.index_prep import _sync_embed_fn
from langgraph_rag.indexing import EmbeddingIndexer
from langgraph_rag.retrieval.cleaner import clean_document
from langgraph_rag.retrieval.embedding.openai_compatible import OpenAICompatibleEmbedder
from langgraph_rag.retrieval.indexing import DocumentChunkIndexer, save_document_chunks
from langgraph_rag.retrieval.schema import Document, DocumentMetadata
from langgraph_rag.retrieval.vectorstore.qdrant import QdrantVectorStore
from langgraph_rag.runtime.config import RagRuntimeConfig
from rag_app.chunk_params import INDEX_CHUNK_COLLECTIONS, chunker_config_for_strategy
from rag_app.config import get_app_state

_REPO_ROOT = Path(__file__).resolve().parents[2]
_UPLOAD_CLEAN = _REPO_ROOT / "data" / "processed_documents" / "uploads"
_UPLOAD_CHUNKS = _REPO_ROOT / "data" / "experiment_chunks"


def _safe_stem(name: str) -> str:
    stem = Path(name).stem
    stem = re.sub(r"[^\w\-.]+", "_", stem).strip("_") or "upload"
    return stem[:80]


async def ingest_upload(
    *,
    filename: str,
    content: bytes | str,
    strategies: tuple[str, ...] = SELECTABLE_CHUNK_STRATEGIES,
) -> dict[str, Any]:
    """上传一份 md/txt，按三种 chunk strategy upsert 到对应 collection。"""
    name = (filename or "upload.md").strip()
    lower = name.lower()
    if not (lower.endswith(".md") or lower.endswith(".txt") or lower.endswith(".mdx")):
        raise ValueError("仅支持 .md / .txt / .mdx")
    text = (
        content.decode("utf-8")
        if isinstance(content, (bytes, bytearray))
        else str(content)
    )
    text = text.strip()
    if not text:
        raise ValueError("文件内容为空")
    if len(text) > 400_000:
        raise ValueError("文件过大（上限约 400KB 文本）")

    api_key = resolve_qwen_api_key()
    if not api_key:
        raise RuntimeError("需要 DashScope API Key 才能 embedding / semantic chunk")

    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
    doc_id = f"upload_{_safe_stem(name)}_{digest}"
    meta = DocumentMetadata(
        source="upload",
        title=Path(name).stem,
        category="uploads",
        relative_path=f"uploads/{name}",
    )
    cleaned = clean_document(
        Document(id=doc_id, content=text, metadata=meta),
    )
    _UPLOAD_CLEAN.mkdir(parents=True, exist_ok=True)
    clean_path = _UPLOAD_CLEAN / f"{doc_id}.json"
    clean_path.write_text(
        cleaned.model_dump_json(indent=2),
        encoding="utf-8",
    )

    runtime = RagRuntimeConfig.from_env()
    embedder = OpenAICompatibleEmbedder(
        api_key=api_key,
        model=runtime.embedding_model,
        dimension=runtime.embedding_dimension,
        base_url=runtime.embedding_base_url,
    )
    embed_fn = _sync_embed_fn(embedder)
    results: list[dict[str, Any]] = []
    try:
        for strategy in strategies:
            collection = INDEX_CHUNK_COLLECTIONS[strategy]
            chunker_cfg = chunker_config_for_strategy(strategy)
            chunker = select_chunk_strategy(
                strategy,
                chunker_cfg,
                embed_fn=embed_fn if strategy == "semantic" else None,
            )
            chunks = stamp_chunk_strategy(
                DocumentChunkIndexer(chunker).index_document(cleaned),
                strategy,
            )
            chunk_dir = _UPLOAD_CHUNKS / collection
            chunk_dir.mkdir(parents=True, exist_ok=True)
            save_document_chunks(chunk_dir / f"{doc_id}_chunks.json", chunks)

            store = QdrantVectorStore(
                collection=collection,
                url=runtime.qdrant_url,
                api_key=runtime.qdrant_api_key,
                vector_size=runtime.embedding_dimension,
            )
            indexer = EmbeddingIndexer(embedder, store)
            batch = 10
            for i in range(0, len(chunks), batch):
                await indexer.index_chunks(chunks[i : i + batch])
            results.append(
                {
                    "chunk_strategy": strategy,
                    "collection": collection,
                    "chunks": len(chunks),
                }
            )
    finally:
        await embedder.aclose()

    app = get_app_state()
    app.ensure_default_collection(refresh=True)
    app.document_count = (app.document_count or 0) + 1
    return {
        "document_id": doc_id,
        "source_path": f"uploads/{name}",
        "strategies": results,
        "hint": "Switch chunk strategy on Assistant to query the updated indexes.",
    }
