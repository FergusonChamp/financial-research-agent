"""组装 Embedder / Qdrant / Retriever / ModelRouter / LangGraph → RAGRunner。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agent_base.context import ContextBuilder, ContextPolicy
from agent_base.llm.providers.deepseek import DeepSeekProvider
from agent_base.llm.providers.qwen import resolve_qwen_api_key
from agent_base.llm.registry import ProviderRegistry
from agent_base.llm.router import ModelRoute, ModelRouter
from agent_base.memory.long_term import InMemoryLongTermMemory, LongTermMemory
from agent_base.tracing import JsonFileTraceStorage, TraceCollector
from langgraph_rag.agent.workflow import build_rag_graph
from langgraph_rag.chunking.selector import normalize_chunk_strategy
from langgraph_rag.context.assembler import ContextAssembler
from langgraph_rag.context.selector import ContextSelector
from langgraph_rag.memory import ConversationMemoryAdapter, VectorLongTermMemory
from langgraph_rag.query import LLMQueryRewriter, QueryDecomposer
from langgraph_rag.reranking import PassthroughReranker, Reranker
from langgraph_rag.reranking.dashscope import DashScopeReranker
from langgraph_rag.retrieval.embedding.openai_compatible import OpenAICompatibleEmbedder
from langgraph_rag.retrieval.retriever.vector import VectorRetriever
from langgraph_rag.retrieval.strategies import create_retrieval_strategy
from langgraph_rag.retrieval.vectorstore.qdrant import QdrantVectorStore
from langgraph_rag.runtime.config import RagRuntimeConfig
from langgraph_rag.runtime.rag_runner import RAGRunner

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_CHUNKS = _REPO_ROOT / "data" / "chunks"


def _build_reranker(config: RagRuntimeConfig, api_key: str) -> Reranker:
    key = (config.reranker or "passthrough").strip().lower()
    if key in {"", "passthrough", "none", "off"}:
        return PassthroughReranker()
    if key in {"dashscope", "gte-rerank", "gte"}:
        return DashScopeReranker(
            api_key=api_key,
            top_n=config.top_k,
        )
    raise ValueError(f"未知 RAG_RERANKER={config.reranker!r}；可用: passthrough|dashscope")


def _bm25_chunks_root(config: RagRuntimeConfig) -> Path:
    """优先 bm25_chunks_dir；否则按 collection 名找 experiment_chunks。"""
    if config.bm25_chunks_dir:
        root = Path(config.bm25_chunks_dir)
        if not root.is_absolute():
            root = _REPO_ROOT / root
        return root
    coll = (config.qdrant_collection or "").strip()
    if coll:
        exp = _REPO_ROOT / "data" / "experiment_chunks" / coll
        if exp.is_dir():
            return exp
    return _DEFAULT_CHUNKS


def _load_bm25_chunks(config: RagRuntimeConfig) -> list[Any] | None:
    key = (config.retrieval_strategy or "dense").strip().lower()
    if key not in {"bm25", "hybrid"}:
        return None
    root = _bm25_chunks_root(config)
    if not root.is_dir():
        raise ValueError(
            f"{key} 需要本地 chunk 语料目录，但未找到: {root}. "
            "请先运行 python scripts/prepare_indexes.py "
            "或在 Knowledge 页上传文档（会写入 data/experiment_chunks/<collection>）。"
        )
    from langgraph_rag.indexing import load_chunks_dir

    chunks, _ = load_chunks_dir(root)
    loaded = list(chunks)
    if not loaded:
        raise ValueError(
            f"{key} 语料目录为空: {root}. "
            "请先运行 python scripts/prepare_indexes.py "
            "或上传文档生成 experiment_chunks。"
        )
    return loaded


def create_rag_runner(
    config: RagRuntimeConfig,
    *,
    conversation_memory: ConversationMemoryAdapter | None = None,
    long_term_memory: LongTermMemory | None = None,
    model_router: ModelRouter | None = None,
) -> RAGRunner:
    """按配置接线已有组件；不在此写业务节点逻辑。

    conversation_memory / long_term_memory 可注入以便 跨轮复用。
    """
    api_key = resolve_qwen_api_key()
    if not api_key:
        raise RuntimeError(
            "未找到 DashScope / 通义 API Key。"
            "请设置环境变量 dashscope.api_key（或 DASHSCOPE_API_KEY / QWEN_API_KEY）。"
        )

    chunk_strategy = normalize_chunk_strategy(config.chunk_strategy)
    reranker = _build_reranker(config, api_key)
    use_candidates = reranker.name != "passthrough"
    retrieve_k = (
        max(config.top_k, config.retrieve_candidate_k)
        if use_candidates
        else config.top_k
    )

    embedder = OpenAICompatibleEmbedder(
        api_key=api_key,
        model=config.embedding_model,
        dimension=config.embedding_dimension,
        base_url=config.embedding_base_url,
    )
    store = QdrantVectorStore(
        collection=config.qdrant_collection,
        url=config.qdrant_url,
        api_key=config.qdrant_api_key,
        vector_size=config.embedding_dimension,
    )
    retriever = VectorRetriever(embedder, store)

    if model_router is None:
        registry = ProviderRegistry()
        registry.register(DeepSeekProvider())
        model_router = ModelRouter(registry)
        route_params: dict = {"temperature": config.temperature}
        if config.max_tokens is not None:
            route_params["max_tokens"] = config.max_tokens
        model_router.add_route(
            ModelRoute(
                alias=config.model_alias,
                provider="deepseek",
                model=config.chat_model,
                params=route_params,
            )
        )

    collector: TraceCollector | None = None
    storage: JsonFileTraceStorage | None = None
    if config.trace_enabled:
        collector = TraceCollector()
        storage = JsonFileTraceStorage(config.trace_dir)

    bm25_chunks = _load_bm25_chunks(config)
    strategy = create_retrieval_strategy(
        config.retrieval_strategy,
        retriever=retriever,
        filters=config.retrieval_filters,
        bm25_chunks=bm25_chunks,
        model_router=model_router,
        model_alias=config.model_alias,
    )
    rewriter = LLMQueryRewriter(
        model_router,
        model_alias=config.model_alias,
        enabled=config.query_rewrite,
    )
    decomposer = QueryDecomposer(
        model_router,
        model_alias=config.model_alias,
        enabled=config.query_decompose,
    )

    context_builder = ContextBuilder(
        ContextPolicy(
            max_items=config.max_chunks,
            max_chars_per_item=config.max_context_length,
        )
    )
    context_selector = ContextSelector(max_chars=config.max_context_length)
    context_assembler = ContextAssembler()

    conversation = conversation_memory or ConversationMemoryAdapter()
    if long_term_memory is not None:
        long_term = long_term_memory
    elif not config.memory_enabled:
        from agent_base.memory.long_term import NoOpLongTermMemory

        long_term = NoOpLongTermMemory()
    elif os_getenv_flag("RAG_VECTOR_LTM"):
        mem_store = QdrantVectorStore(
            collection=config.memory_collection,
            url=config.qdrant_url,
            api_key=config.qdrant_api_key,
            vector_size=config.embedding_dimension,
        )
        long_term = VectorLongTermMemory(embedder, mem_store)
    else:
        long_term = InMemoryLongTermMemory()

    run_metadata: dict[str, Any] = {
        "chunk_strategy": chunk_strategy,
        "retrieval_method": strategy.name,
        "reranker": reranker.name,
        "memory_enabled": config.memory_enabled,
    }
    graph = build_rag_graph(
        retriever=retriever,
        model_router=model_router,
        model_alias=config.model_alias,
        top_k=retrieve_k,
        final_top_k=config.top_k,
        trace_collector=collector,
        retrieval_strategy=strategy,
        retrieval_filters=config.retrieval_filters,
        reranker=reranker,
        context_builder=context_builder,
        context_selector=context_selector,
        context_assembler=context_assembler,
        expand_parent_context=config.expand_parent_context
        or chunk_strategy == "parent_child",
        pipeline_metadata=run_metadata,
        conversation_memory=conversation,
        long_term_memory=long_term,
        query_rewriter=rewriter,
        query_decomposer=decomposer,
    )
    runner = RAGRunner(
        graph,
        collector=collector,
        storage=storage,
        run_metadata=run_metadata,
    )
    runner.model_router = model_router  # type: ignore[attr-defined]
    runner.model_alias = config.model_alias  # type: ignore[attr-defined]
    runner.conversation_memory = conversation  # type: ignore[attr-defined]
    return runner


def os_getenv_flag(name: str, default: str = "") -> bool:
    import os

    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}
