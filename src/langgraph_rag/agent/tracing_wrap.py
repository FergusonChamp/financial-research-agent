"""RAG 图节点 tracing wrapper：从 state / 返回值摘录，不改业务节点。"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from typing import Any

from agent_base.tracing import TraceCollector

NodeFn = Callable[[Any], Awaitable[dict[str, Any]]]

_ANSWER_MAX_CHARS = 4000


def summarize_chunks(chunks: list[Any] | None) -> list[dict[str, Any]]:
    """检索结果精简为 Trace Viewer 所需字段。"""
    out: list[dict[str, Any]] = []
    for chunk in chunks or []:
        if isinstance(chunk, dict):
            chunk_id = chunk.get("chunk_id", "")
            score = chunk.get("score")
            metadata = chunk.get("metadata") or {}
        else:
            chunk_id = getattr(chunk, "chunk_id", "")
            score = getattr(chunk, "score", None)
            metadata = getattr(chunk, "metadata", None) or {}
        if not isinstance(metadata, dict):
            metadata = {}
        summary = {
            "chunk_id": chunk_id,
            "score": score,
            "source_path": metadata.get("source_path", ""),
        }
        chunk_strategy = metadata.get("chunk_strategy") or metadata.get(
            "chunker_type"
        )
        if chunk_strategy is not None:
            summary["chunk_strategy"] = chunk_strategy
        if metadata.get("hyde_queries_count") is not None:
            summary["hyde_queries_count"] = metadata["hyde_queries_count"]
        out.append(summary)
    return out


def summarize_context_items(items: list[Any] | None) -> list[dict[str, Any]]:
    """上下文条目按安全摘要落入 trace，不记录完整大段正文。"""
    out: list[dict[str, Any]] = []
    for item in items or []:
        if isinstance(item, dict):
            item_id = item.get("id", "")
            item_type = item.get("type", "")
            content = item.get("content", "")
            priority = item.get("priority", 0)
            metadata = item.get("metadata") or {}
        else:
            item_id = getattr(item, "id", "")
            item_type = getattr(item, "type", "")
            content = getattr(item, "content", "")
            priority = getattr(item, "priority", 0)
            metadata = getattr(item, "metadata", None) or {}
        if not isinstance(metadata, dict):
            metadata = {}
        out.append(
            {
                "id": item_id,
                "type": str(item_type),
                "priority": priority,
                "preview": _truncate(content, 180),
                "memory_kind": metadata.get("memory_kind"),
                "source_path": metadata.get("source_path", ""),
            }
        )
    return out


def _message_total_chars(messages: list[Any] | None) -> int:
    total = 0
    for msg in messages or []:
        if isinstance(msg, dict):
            total += len(str(msg.get("content") or ""))
        else:
            total += len(str(getattr(msg, "content", "") or ""))
    return total


def _truncate(text: Any, limit: int = _ANSWER_MAX_CHARS) -> str:
    s = "" if text is None else str(text)
    if len(s) <= limit:
        return s
    return s[:limit] + f"...(+{len(s) - limit} chars)"


def extract_span_io(
    name: str,
    state: Any,
    result: dict[str, Any],
    *,
    model_alias: str | None = None,
) -> tuple[Any, Any, dict[str, Any]]:
    """按节点名提取 (input, output, metadata)。"""
    meta: dict[str, Any] = {}
    if name == "router":
        need = result.get("need_rag")
        meta["need_rag"] = need
        meta["route"] = "rag" if need else "direct"
        return (
            {"query": state.get("query")},
            {
                "need_rag": need,
                "reason": result.get("route_reason"),
                "route": meta["route"],
            },
            meta,
        )
    if name == "load_memory":
        items = result.get("context_items") or []
        mem_n = 0
        stm_n = 0
        ltm_n = 0
        for it in items:
            t = (
                getattr(it, "type", None)
                if not isinstance(it, dict)
                else it.get("type")
            )
            if str(t) == "memory":
                mem_n += 1
                metadata = (
                    getattr(it, "metadata", None)
                    if not isinstance(it, dict)
                    else it.get("metadata")
                ) or {}
                kind = metadata.get("memory_kind") if isinstance(metadata, dict) else None
                if kind == "short_term":
                    stm_n += 1
                elif kind == "long_term":
                    ltm_n += 1
        meta["memory_item_count"] = mem_n
        meta["stm_hits"] = stm_n
        meta["ltm_hits"] = ltm_n
        return (
            {"query": state.get("query")},
            {
                "memory_item_count": mem_n,
                "stm_hits": stm_n,
                "ltm_hits": ltm_n,
                "memory_items": [
                    item
                    for item in summarize_context_items(items)
                    if item["type"] == "memory"
                ],
                "context_item_count": len(items),
            },
            meta,
        )
    if name == "direct_answer":
        meta["route"] = "direct"
        return (
            {"query": state.get("query")},
            {"answer": _truncate(result.get("answer"))},
            meta,
        )
    if name == "save_memory":
        return ({}, {"saved": True}, meta)
    if name == "query_enhancer":
        return (
            {"query": state.get("query")},
            {"rewritten_queries": result.get("rewritten_queries")},
            meta,
        )
    if name == "retrieval":
        queries = state.get("rewritten_queries") or []
        return (
            {
                "query": queries[0] if queries else state.get("query"),
                "queries": list(queries),
            },
            {"retrieved_chunks": summarize_chunks(result.get("retrieved_chunks"))},
            meta,
        )
    if name == "rerank":
        before_chunks = state.get("retrieved_chunks") or []
        after_chunks = result.get("retrieved_chunks") or []
        before = len(before_chunks)
        after = len(after_chunks)
        meta["input_count"] = before
        meta["output_count"] = after
        before_scores = summarize_chunks(before_chunks)
        after_scores = summarize_chunks(after_chunks)
        return (
            {"chunk_count": before, "before_scores": before_scores},
            {
                "chunk_count": after,
                "input_count": before,
                "output_count": after,
                "before_scores": before_scores,
                "after_scores": after_scores,
            },
            meta,
        )
    if name == "context":
        items = result.get("context_items")
        if items is None:
            items = state.get("context_items") or []
        messages = result.get("messages") or []
        meta["final_context_count"] = len(items)
        return (
            {"context_item_count": len(items)},
            {
                "message_count": len(messages),
                "total_chars": _message_total_chars(messages),
                "final_context_count": len(items),
                "context_items": summarize_context_items(items),
            },
            meta,
        )
    if name == "generation":
        messages = state.get("messages") or []
        if model_alias:
            meta["model_alias"] = model_alias
        return (
            {"message_count": len(messages)},
            {"answer": _truncate(result.get("answer"))},
            meta,
        )
    if name == "verification":
        reason = str(result.get("verification_result") or "")
        conf = None
        match = re.search(r"confidence=([0-9.]+)", reason)
        if match:
            try:
                conf = float(match.group(1))
            except ValueError:
                conf = None
        if conf is not None:
            meta["verification_confidence"] = conf
        return (
            {},
            {
                "verified": result.get("verified"),
                "reason": reason,
                "confidence": conf,
            },
            meta,
        )
    return {"state_keys": list(state.keys()) if hasattr(state, "keys") else None}, result, meta


def wrap_node(
    name: str,
    fn: NodeFn,
    collector: TraceCollector,
    *,
    model_alias: str | None = None,
    span_metadata: dict[str, Any] | None = None,
) -> NodeFn:
    """包装节点：自动计时并记录约定字段。"""

    async def traced(state: Any) -> dict[str, Any]:
        span = collector.start_span(name)
        try:
            result = await fn(state)
            inp, out, meta = extract_span_io(
                name, state, result, model_alias=model_alias
            )
            if span_metadata:
                meta = {**meta, **span_metadata}
            span.input = inp
            collector.end_span(output=out, status="ok", metadata=meta)
            return result
        except Exception as exc:
            collector.end_span(status="error", error=str(exc))
            raise

    traced.__name__ = getattr(fn, "__name__", name)
    traced.__qualname__ = getattr(fn, "__qualname__", name)
    return traced
