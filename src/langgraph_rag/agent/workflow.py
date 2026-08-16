"""构建可 compile 的 RAG LangGraph（含 Router 条件边）。"""

from __future__ import annotations

from typing import Any

try:
    from langgraph.graph import END, START, StateGraph
except ImportError as exc:
    raise ImportError(
        "缺少依赖 langgraph。请先安装: pip install -e \".[workflow,retrieval]\""
    ) from exc

from agent_base.context import ContextBuilder
from agent_base.llm.router import ModelRouter
from agent_base.memory.long_term import LongTermMemory, NoOpLongTermMemory
from agent_base.prompt import PromptRegistry
from agent_base.tracing import TraceCollector
from langgraph_rag.agent import nodes as rag_nodes
from langgraph_rag.agent.state import RAGAgentState
from langgraph_rag.agent.tracing_wrap import wrap_node
from langgraph_rag.context.assembler import ContextAssembler
from langgraph_rag.context.selector import ContextSelector
from langgraph_rag.memory import ConversationMemoryAdapter
from langgraph_rag.prompts import load_rag_prompt_registry
from langgraph_rag.query import LLMQueryRewriter, QueryDecomposer
from langgraph_rag.reranking import PassthroughReranker, Reranker
from langgraph_rag.retrieval.retriever.vector import VectorRetriever
from langgraph_rag.retrieval.strategies import (
    DenseVectorRetrievalStrategy,
    RetrievalStrategy,
)


def build_rag_graph(
    *,
    retriever: VectorRetriever,
    model_router: ModelRouter,
    model_alias: str,
    prompt_registry: PromptRegistry | None = None,
    context_builder: ContextBuilder | None = None,
    context_selector: ContextSelector | None = None,
    context_assembler: ContextAssembler | None = None,
    top_k: int = 5,
    final_top_k: int | None = None,
    trace_collector: TraceCollector | None = None,
    retrieval_strategy: RetrievalStrategy | None = None,
    retrieval_filters: dict[str, Any] | None = None,
    reranker: Reranker | None = None,
    expand_parent_context: bool = False,
    pipeline_metadata: dict[str, Any] | None = None,
    conversation_memory: ConversationMemoryAdapter | None = None,
    long_term_memory: LongTermMemory | None = None,
    query_rewriter: LLMQueryRewriter | None = None,
    query_decomposer: QueryDecomposer | None = None,
) -> Any:
    """组装带条件边的 RAG 图：router → (direct | RAG pipeline)。"""
    registry = prompt_registry or load_rag_prompt_registry()
    builder = context_builder or ContextBuilder()
    selector = context_selector
    assembler = context_assembler or ContextAssembler()
    strategy = retrieval_strategy or DenseVectorRetrievalStrategy(retriever)
    rr = reranker or PassthroughReranker()
    keep_k = final_top_k if final_top_k is not None else top_k
    pipe_meta = dict(pipeline_metadata or {})
    pipe_meta.setdefault("retrieval_method", strategy.name)
    pipe_meta.setdefault("reranker", getattr(rr, "name", rr.__class__.__name__))
    stm = conversation_memory or ConversationMemoryAdapter()
    ltm: LongTermMemory = long_term_memory or NoOpLongTermMemory()

    router_fn = rag_nodes.rag_router_node
    load_memory_fn = rag_nodes.create_load_memory_node(stm, ltm)
    enhance_fn = rag_nodes.create_query_enhancer_node(
        rewriter=query_rewriter,
        decomposer=query_decomposer,
    )
    retrieval_fn = rag_nodes.create_retrieval_node(
        strategy=strategy,
        top_k=top_k,
        filters=retrieval_filters,
        expand_parent_context=expand_parent_context,
        assembler=assembler,
    )
    rerank_fn = rag_nodes.create_rerank_node(
        rr,
        final_top_k=keep_k,
        expand_parent_context=expand_parent_context,
    )
    context_fn = rag_nodes.create_context_node(
        builder, selector=selector, assembler=assembler
    )
    generation_fn = rag_nodes.create_generation_node(
        prompt_registry=registry,
        model_router=model_router,
        model_alias=model_alias,
        context_builder=builder,
        assembler=assembler,
    )
    verification_fn = rag_nodes.create_verification_node(assembler=assembler)
    direct_fn = rag_nodes.create_direct_answer_node(
        model_router, model_alias, assembler=assembler
    )
    save_memory_fn = rag_nodes.create_save_memory_node(stm, ltm)

    if trace_collector is not None:
        router_fn = wrap_node("router", router_fn, trace_collector)
        load_memory_fn = wrap_node("load_memory", load_memory_fn, trace_collector)
        enhance_fn = wrap_node("query_enhancer", enhance_fn, trace_collector)
        retrieval_fn = wrap_node(
            "retrieval",
            retrieval_fn,
            trace_collector,
            span_metadata={
                "strategy": strategy.name,
                "retrieval_method": strategy.name,
                "chunk_strategy": pipe_meta.get("chunk_strategy"),
            },
        )
        rerank_fn = wrap_node(
            "rerank",
            rerank_fn,
            trace_collector,
            span_metadata={"reranker": pipe_meta.get("reranker")},
        )
        context_fn = wrap_node("context", context_fn, trace_collector)
        generation_fn = wrap_node(
            "generation",
            generation_fn,
            trace_collector,
            model_alias=model_alias,
        )
        verification_fn = wrap_node(
            "verification", verification_fn, trace_collector
        )
        direct_fn = wrap_node(
            "direct_answer",
            direct_fn,
            trace_collector,
            model_alias=model_alias,
            span_metadata={"route": "direct"},
        )
        save_memory_fn = wrap_node("save_memory", save_memory_fn, trace_collector)

    graph = StateGraph(RAGAgentState)
    graph.add_node("router", router_fn)
    graph.add_node("load_memory", load_memory_fn)
    graph.add_node("query_enhancer", enhance_fn)
    graph.add_node("retrieval", retrieval_fn)
    graph.add_node("rerank", rerank_fn)
    graph.add_node("context", context_fn)
    graph.add_node("generation", generation_fn)
    graph.add_node("verification", verification_fn)
    graph.add_node("direct_answer", direct_fn)
    graph.add_node("save_memory", save_memory_fn)

    graph.add_edge(START, "router")
    graph.add_edge("router", "load_memory")
    graph.add_conditional_edges(
        "load_memory",
        rag_nodes.route_after_memory,
        {
            "query_enhancer": "query_enhancer",
            "direct_answer": "direct_answer",
        },
    )
    graph.add_edge("query_enhancer", "retrieval")
    graph.add_edge("retrieval", "rerank")
    graph.add_edge("rerank", "context")
    graph.add_edge("context", "generation")
    graph.add_edge("generation", "verification")
    graph.add_edge("verification", "save_memory")
    graph.add_edge("direct_answer", "save_memory")
    graph.add_edge("save_memory", END)

    return graph.compile()
