"""RAG 运行时配置：环境变量 + 默认值（无复杂 config 框架）。"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

_DEFAULT_EMBED_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"
_DEFAULT_COLLECTION = "langgraph_rag_chunks"
_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_TRACE_DIR = str(_REPO_ROOT / "logs" / "traces")


def _env_flag(name: str, default: str = "") -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


def _parse_filters(raw: str | None) -> dict[str, Any] | None:
    text = (raw or "").strip()
    if not text:
        return None
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("RAG_RETRIEVAL_FILTERS 须为 JSON object")
    return dict(data)


class RagRuntimeConfig(BaseModel):
    """端到端 RAG 组装参数。"""

    model_alias: str = "chat.deepseek"
    chat_model: str = "deepseek-v4-pro"
    embedding_model: str = "text-embedding-v3"
    embedding_dimension: int = Field(default=1024, gt=0)
    embedding_base_url: str = _DEFAULT_EMBED_BASE
    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_collection: str = _DEFAULT_COLLECTION
    qdrant_api_key: str | None = None
    top_k: int = Field(default=5, gt=0)
    retrieve_candidate_k: int = Field(default=50, gt=0)
    retrieval_strategy: str = "dense"
    retrieval_filters: dict[str, Any] | None = None
    chunk_strategy: str = "recursive"
    reranker: str = "passthrough"
    bm25_chunks_dir: str | None = None
    memory_enabled: bool = True
    memory_collection: str = "rag_ltm_memory"
    query_rewrite: bool = True
    query_decompose: bool = True
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, gt=0)
    max_chunks: int | None = None
    max_context_length: int = Field(default=4000, gt=0)
    expand_parent_context: bool = False
    trace_enabled: bool = False
    trace_dir: str = _DEFAULT_TRACE_DIR

    @classmethod
    def from_env(cls) -> RagRuntimeConfig:
        """从环境变量加载；缺失项使用默认值。"""
        dim_raw = os.getenv("RAG_EMBEDDING_DIMENSION", "1024")
        top_k_raw = os.getenv("RAG_TOP_K", "5")
        cand_raw = os.getenv("RAG_RETRIEVE_CANDIDATE_K", "50")
        temp_raw = os.getenv("RAG_TEMPERATURE", "0.2")
        max_tokens_raw = os.getenv("RAG_MAX_TOKENS", "").strip()
        max_chunks_raw = os.getenv("RAG_MAX_CHUNKS", "").strip()
        max_ctx_raw = os.getenv("RAG_MAX_CONTEXT_LENGTH", "4000")
        qdrant_key = os.getenv("QDRANT_API_KEY") or None
        filters = _parse_filters(os.getenv("RAG_RETRIEVAL_FILTERS"))
        return cls(
            model_alias=os.getenv("RAG_MODEL_ALIAS", "chat.deepseek"),
            chat_model=os.getenv("RAG_CHAT_MODEL", "deepseek-v4-pro"),
            embedding_model=os.getenv("RAG_EMBEDDING_MODEL", "text-embedding-v3"),
            embedding_dimension=int(dim_raw),
            embedding_base_url=os.getenv("QWEN_BASE_URL", _DEFAULT_EMBED_BASE),
            qdrant_url=os.getenv("QDRANT_URL", "http://127.0.0.1:6333"),
            qdrant_collection=os.getenv("QDRANT_COLLECTION", _DEFAULT_COLLECTION),
            qdrant_api_key=qdrant_key,
            top_k=int(top_k_raw),
            retrieve_candidate_k=int(cand_raw),
            retrieval_strategy=os.getenv("RAG_RETRIEVAL_STRATEGY", "dense"),
            retrieval_filters=filters,
            chunk_strategy=os.getenv("RAG_CHUNK_STRATEGY", "recursive"),
            reranker=os.getenv("RAG_RERANKER", "passthrough").strip().lower(),
            bm25_chunks_dir=os.getenv("RAG_BM25_CHUNKS_DIR") or None,
            memory_enabled=_env_flag("RAG_MEMORY", "true"),
            memory_collection=os.getenv("RAG_MEMORY_COLLECTION", "rag_ltm_memory"),
            query_rewrite=_env_flag("RAG_QUERY_REWRITE", "true"),
            query_decompose=_env_flag("RAG_QUERY_DECOMPOSE", "true"),
            temperature=float(temp_raw),
            max_tokens=int(max_tokens_raw) if max_tokens_raw else None,
            max_chunks=int(max_chunks_raw) if max_chunks_raw else None,
            max_context_length=int(max_ctx_raw),
            expand_parent_context=_env_flag("RAG_EXPAND_PARENT_CONTEXT"),
            trace_enabled=_env_flag("RAG_TRACE"),
            trace_dir=os.getenv("RAG_TRACE_DIR", _DEFAULT_TRACE_DIR),
        )
