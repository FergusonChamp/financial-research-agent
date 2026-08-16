"""RAG DAG 节点：路由 / 增强 / 检索 / rerank / context / generation / verification。"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from agent_base.context import ContextBuilder, ContextItem, ContextItemType
from agent_base.graph.nodes.llm import LLMNode
from agent_base.llm.router import ModelRouter
from agent_base.llm.types import ChatMessage, Role
from agent_base.memory.long_term import (
    LongTermMemory,
    MemoryRecord,
    NoOpLongTermMemory,
)
from agent_base.prompt import PromptRegistry
from agent_base.prompt_injection import NodePromptBinding, PromptInjector
from langgraph_rag.agent.state import RAGAgentState
from langgraph_rag.context import vector_results_to_context_items
from langgraph_rag.context.assembler import ContextAssembler
from langgraph_rag.context.selector import ContextSelector
from langgraph_rag.memory import (
    ConversationMemoryAdapter,
    records_to_context_items,
    turns_to_context_items,
)
from langgraph_rag.prompts import PROMPT_ID_RAG_ANSWER_SYSTEM
from langgraph_rag.query import LLMQueryRewriter, QueryDecomposer, QueryEnhancer
from langgraph_rag.reranking import PassthroughReranker, Reranker
from langgraph_rag.retrieval.retriever.vector import VectorRetriever
from langgraph_rag.retrieval.strategies import (
    DenseVectorRetrievalStrategy,
    RetrievalStrategy,
)
from langgraph_rag.routing import RAGRouter
from langgraph_rag.verification import CitationVerifier

NodeFn = Callable[[RAGAgentState], Awaitable[dict[str, Any]]]

_DIRECT_SYSTEM = (
    "You are a helpful assistant. Answer briefly and conversationally. "
    "Do not invent knowledge-base citations."
)


def _session_id(state: RAGAgentState) -> str:
    meta = state.get("metadata") or {}
    if isinstance(meta, dict):
        sid = meta.get("session_id") or meta.get("conversation_id")
        if sid:
            return str(sid)
    return "default"


def _tenant_id(state: RAGAgentState) -> str:
    meta = state.get("metadata") or {}
    if isinstance(meta, dict):
        tid = meta.get("tenant_id")
        if tid:
            return str(tid)
    return "default"


def _query_user_item(state: RAGAgentState) -> ContextItem | None:
    q = state.get("query")
    if q is None or not str(q).strip():
        return None
    return ContextItem(
        id="user-query",
        type=ContextItemType.USER.value,
        content=str(q).strip(),
        priority=90,
        metadata={"role": "query"},
    )


async def rag_router_node(state: RAGAgentState) -> dict[str, Any]:
    """规则路由：写入 need_rag + route_reason。"""
    query = state.get("query")
    result = RAGRouter().route("" if query is None else str(query))
    return {
        "need_rag": bool(result["need_rag"]),
        "route_reason": str(result["reason"]),
    }


def route_after_router(state: RAGAgentState) -> str:
    """旧图兼容路由；新图在 Router 后固定进入 load_memory。"""
    if state.get("need_rag"):
        return "load_memory"
    return "direct_answer"


def route_after_memory(state: RAGAgentState) -> str:
    """记忆加载后按 need_rag 进入 RAG 或直答支路。"""
    if state.get("need_rag"):
        return "query_enhancer"
    return "direct_answer"


async def query_enhancer_node(state: RAGAgentState) -> dict[str, Any]:
    """兼容旧导入：仅 normalize。"""
    return await create_query_enhancer_node()(state)


def create_query_enhancer_node(
    rewriter: LLMQueryRewriter | None = None,
    decomposer: QueryDecomposer | None = None,
) -> NodeFn:
    """normalize → optional LLM rewrite → optional decompose → rewritten_queries。"""
    rr = rewriter
    de = decomposer

    async def query_enhancer_node(state: RAGAgentState) -> dict[str, Any]:
        query = state.get("query")
        if query is None or not str(query).strip():
            raise ValueError("state.query 不能为空")
        normalized = QueryEnhancer.normalize(str(query))
        rewritten = normalized
        if rr is not None:
            rewritten = await rr.rewrite(normalized) or normalized
        queries = [rewritten]
        if de is not None:
            queries = await de.decompose(rewritten)
        if not queries:
            queries = [normalized]
        # 轻量 STATE 上下文
        state_item = ContextItem(
            id="route-state",
            type=ContextItemType.STATE.value,
            content=(
                f"need_rag={state.get('need_rag')}; "
                f"route_reason={state.get('route_reason')}"
            ),
            priority=20,
            metadata={"kind": "route"},
        )
        prior = list(state.get("context_items") or [])
        return {
            "rewritten_queries": queries,
            "context_items": prior + [state_item],
        }

    return query_enhancer_node


def create_load_memory_node(
    conversation: ConversationMemoryAdapter | None = None,
    long_term: LongTermMemory | None = None,
    *,
    ltm_top_k: int = 3,
) -> NodeFn:
    """加载 STM turns + LTM hits → MEMORY ContextItem。"""
    stm = conversation or ConversationMemoryAdapter()
    ltm: LongTermMemory = long_term or NoOpLongTermMemory()

    async def load_memory_node(state: RAGAgentState) -> dict[str, Any]:
        sid = _session_id(state)
        tid = _tenant_id(state)
        query = str(state.get("query") or "")
        turns = await stm.get_turns(sid)
        records = await ltm.search(query, tenant_id=tid, top_k=ltm_top_k)
        memory_items = turns_to_context_items(turns) + records_to_context_items(
            records
        )
        user_item = _query_user_item(state)
        existing = list(state.get("context_items") or [])
        merged: list[Any] = []
        if user_item is not None:
            merged.append(user_item)
        merged.extend(memory_items)
        merged.extend(existing)
        return {"context_items": merged}

    return load_memory_node


def create_save_memory_node(
    conversation: ConversationMemoryAdapter | None = None,
    long_term: LongTermMemory | None = None,
) -> NodeFn:
    """写入 STM，并将用户原话最小写入 LTM（不调用 LLM）。"""
    stm = conversation or ConversationMemoryAdapter()
    ltm: LongTermMemory = long_term or NoOpLongTermMemory()

    async def save_memory_node(state: RAGAgentState) -> dict[str, Any]:
        sid = _session_id(state)
        tid = _tenant_id(state)
        query = str(state.get("query") or "").strip()
        answer = str(state.get("answer") or "").strip()
        if query:
            await stm.append_turn(sid, "user", query)
            if not isinstance(ltm, NoOpLongTermMemory):
                await ltm.write(
                    MemoryRecord(
                        id=f"conversation-{sid}-{uuid4().hex}",
                        content=query,
                        metadata={
                            "session_id": sid,
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                            "source": "conversation",
                        },
                    ),
                    tenant_id=tid,
                )
        if answer:
            await stm.append_turn(sid, "assistant", answer)
        return {}

    return save_memory_node


def create_direct_answer_node(
    model_router: ModelRouter,
    model_alias: str,
    *,
    assembler: ContextAssembler | None = None,
) -> NodeFn:
    """无检索直答；复用 ModelRouter。"""
    asm = assembler or ContextAssembler()

    async def direct_answer_node(state: RAGAgentState) -> dict[str, Any]:
        query = state.get("query")
        if query is None or not str(query).strip():
            raise ValueError("state.query 不能为空")
        items = asm.assemble(state.get("context_items"), node="direct_answer")
        messages: list[ChatMessage] = [
            ChatMessage(role=Role.SYSTEM, content=_DIRECT_SYSTEM),
        ]
        for item in items:
            if str(item.type) == ContextItemType.MEMORY.value:
                messages.append(
                    ChatMessage(
                        role=Role.SYSTEM,
                        content=f"[memory]\n{item.content}",
                    )
                )
        messages.append(
            ChatMessage(role=Role.USER, content=str(query).strip())
        )
        result = await model_router.achat(model_alias, messages)
        content = result.message.content if result.message else ""
        return {
            "answer": str(content or ""),
            "retrieved_chunks": [],
            "verified": True,
            "verification_result": "direct_answer;confidence=1.000",
        }

    return direct_answer_node


def create_retrieval_node(
    retriever: VectorRetriever | None = None,
    *,
    top_k: int = 5,
    strategy: RetrievalStrategy | None = None,
    filters: dict[str, Any] | None = None,
    expand_parent_context: bool = False,
    assembler: ContextAssembler | None = None,
) -> NodeFn:
    """注入 RetrievalStrategy；写出 retrieved_chunks + 合并 context_items。"""
    if strategy is None:
        if retriever is None:
            raise ValueError("必须提供 retriever 或 strategy")
        strategy = DenseVectorRetrievalStrategy(retriever)
    asm = assembler or ContextAssembler()

    async def retrieval_node(state: RAGAgentState) -> dict[str, Any]:
        # 按节点策略保留 query/state（不注入 retrieval/memory 进检索逻辑）
        _ = asm.assemble(state.get("context_items"), node="retrieval")
        queries = state.get("rewritten_queries") or []
        if not queries:
            q = state.get("query")
            queries = [str(q).strip()] if q and str(q).strip() else []
        results = await strategy.retrieve(
            list(queries), top_k=top_k, filters=filters
        )
        retrieval_items = vector_results_to_context_items(
            results, expand_parent_context=expand_parent_context
        )
        prior = [
            x
            for x in (state.get("context_items") or [])
            if not (
                isinstance(x, ContextItem)
                and str(x.type) == ContextItemType.RETRIEVAL.value
            )
            and not (
                isinstance(x, dict)
                and str(x.get("type")) == ContextItemType.RETRIEVAL.value
            )
        ]
        return {
            "retrieved_chunks": results,
            "context_items": list(prior) + list(retrieval_items),
        }

    return retrieval_node


def create_rerank_node(
    reranker: Reranker | None = None,
    *,
    final_top_k: int = 5,
    expand_parent_context: bool = False,
) -> NodeFn:
    """Rerank 后更新 retrieved_chunks，并重算 retrieval context_items。"""
    rr = reranker or PassthroughReranker()

    async def rerank_node(state: RAGAgentState) -> dict[str, Any]:
        chunks = list(state.get("retrieved_chunks") or [])
        query = str(state.get("query") or "")
        ranked = await rr.rerank(query, chunks)
        ranked = list(ranked)[: max(1, int(final_top_k))]
        retrieval_items = vector_results_to_context_items(
            ranked, expand_parent_context=expand_parent_context
        )
        prior = [
            x
            for x in (state.get("context_items") or [])
            if not (
                isinstance(x, ContextItem)
                and str(x.type) == ContextItemType.RETRIEVAL.value
            )
            and not (
                isinstance(x, dict)
                and str(x.get("type")) == ContextItemType.RETRIEVAL.value
            )
        ]
        return {
            "retrieved_chunks": ranked,
            "context_items": list(prior) + list(retrieval_items),
        }

    return rerank_node


async def rerank_node(state: RAGAgentState) -> dict[str, Any]:
    """兼容旧导入：默认 PassthroughReranker。"""
    return await create_rerank_node()(state)


def create_context_node(
    builder: ContextBuilder | None = None,
    *,
    selector: ContextSelector | None = None,
    assembler: ContextAssembler | None = None,
) -> NodeFn:
    """Assembler → Selector → ContextBuilder。"""
    context_builder = builder or ContextBuilder()
    context_selector = selector
    asm = assembler or ContextAssembler()

    async def context_node(state: RAGAgentState) -> dict[str, Any]:
        items = asm.assemble(state.get("context_items"), node="generation")
        if context_selector is not None:
            items = list(context_selector.select(items))  # type: ignore[arg-type]
        messages = context_builder.build(items)
        return {"messages": messages, "context_items": items}

    return context_node


def create_generation_node(
    *,
    prompt_registry: PromptRegistry,
    model_router: ModelRouter,
    model_alias: str,
    context_builder: ContextBuilder | None = None,
    assembler: ContextAssembler | None = None,
    node_id: str = "generation",
    prompt_id: str = PROMPT_ID_RAG_ANSWER_SYSTEM,
) -> NodeFn:
    """复用 LLMNode；生成前按 generation 策略装配 context。"""
    injector = PromptInjector(prompt_registry)
    binding = NodePromptBinding(node_id=node_id, prompt_id=prompt_id, priority=100)
    llm_node = LLMNode(
        node_id,
        prompt_binding=binding,
        prompt_injector=injector,
        context_builder=context_builder or ContextBuilder(),
        model_router=model_router,
        model_alias=model_alias,
    )
    asm = assembler or ContextAssembler()

    async def generation_node(state: RAGAgentState) -> dict[str, Any]:
        items = asm.assemble(state.get("context_items"), node="generation")
        payload = dict(state)
        payload["context_items"] = items
        result = await llm_node.execute(payload)  # type: ignore[arg-type]
        return {"answer": result.get("output"), "context_items": items}

    return generation_node


def create_verification_node(
    *,
    assembler: ContextAssembler | None = None,
) -> NodeFn:
    """Citation 校验；仅使用 verification 允许的 context。"""
    asm = assembler or ContextAssembler()

    async def verification_node(state: RAGAgentState) -> dict[str, Any]:
        ctx = asm.assemble(state.get("context_items"), node="verification")
        result = CitationVerifier().verify(state.get("answer"), ctx)
        conf = float(result.get("confidence") or 0.0)
        reason = str(result.get("reason") or "")
        return {
            "verified": bool(result["verified"]),
            "verification_result": f"{reason};confidence={conf:.3f}",
        }

    return verification_node


async def verification_node(state: RAGAgentState) -> dict[str, Any]:
    """兼容旧导入。"""
    return await create_verification_node()(state)
