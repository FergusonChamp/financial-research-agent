"""将原始 TraceRecord JSON 格式化为 结构化的摘要。"""

from __future__ import annotations

from typing import Any


def _span_map(raw: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """按 name 取首次出现的 span（避免同名覆盖导致丢失早期节点）。"""
    out: dict[str, dict[str, Any]] = {}
    for span in raw.get("spans") or []:
        if not isinstance(span, dict):
            continue
        name = span.get("name")
        if not name:
            continue
        key = str(name)
        if key not in out:
            out[key] = span
    return out


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _group_context(items: list[Any]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        grouped.setdefault(str(item.get("type") or "unknown"), []).append(item)
    return grouped


def _parse_verification_result(text: Any) -> dict[str, Any]:
    """兼容 verification_result 字符串：verified;confidence=0.8;reason=..."""
    if not isinstance(text, str) or not text.strip():
        return {}
    parts = [p.strip() for p in text.split(";") if p.strip()]
    out: dict[str, Any] = {}
    for part in parts:
        if "=" in part:
            key, val = part.split("=", 1)
            key = key.strip().lower()
            val = val.strip()
            if key == "confidence":
                try:
                    out["confidence"] = float(val)
                except ValueError:
                    out["confidence"] = val
            else:
                out[key] = val
        elif part.lower() in {"true", "false"}:
            out["verified"] = part.lower() == "true"
        elif part.lower() in {"supported", "weak_overlap", "direct_answer"}:
            out.setdefault("reason", part)
    return out


def build_curated_trace(raw: dict[str, Any]) -> dict[str, Any]:
    """构造 Overview + Pipeline；不修改 Trace schema。"""
    if not isinstance(raw, dict):
        raw = {}
    spans = _span_map(raw)
    router = spans.get("router", {})
    memory = spans.get("load_memory", {})
    query = spans.get("query_enhancer", {})
    retrieval = spans.get("retrieval", {})
    rerank = spans.get("rerank", {})
    context = spans.get("context", {})
    generation = spans.get("generation") or spans.get("direct_answer", {})
    verification = spans.get("verification", {})

    router_out = _dict(router.get("output"))
    router_meta = _dict(router.get("metadata"))
    memory_out = _dict(memory.get("output"))
    memory_meta = _dict(memory.get("metadata"))
    query_in = _dict(query.get("input"))
    query_out = _dict(query.get("output"))
    retrieval_in = _dict(retrieval.get("input"))
    retrieval_out = _dict(retrieval.get("output"))
    retrieval_meta = _dict(retrieval.get("metadata"))
    rerank_out = _dict(rerank.get("output"))
    context_out = _dict(context.get("output"))
    generation_out = _dict(generation.get("output"))
    generation_meta = _dict(generation.get("metadata"))
    verification_out = _dict(verification.get("output"))
    verification_meta = _dict(verification.get("metadata"))
    trace_meta = _dict(raw.get("metadata"))

    parsed_vr = _parse_verification_result(
        verification_out.get("verification_result")
        or verification_out.get("reason")
    )

    total_latency = sum(
        float(span.get("duration_ms") or 0.0)
        for span in raw.get("spans") or []
        if isinstance(span, dict)
    )
    rewritten = list(query_out.get("rewritten_queries") or [])
    chunks = list(retrieval_out.get("retrieved_chunks") or [])
    hyde_count = next(
        (
            chunk.get("hyde_queries_count")
            for chunk in chunks
            if isinstance(chunk, dict) and chunk.get("hyde_queries_count") is not None
        ),
        None,
    )
    context_items = list(context_out.get("context_items") or [])

    verified = verification_out.get("verified")
    if verified is None:
        verified = verification_meta.get("verified")
    if verified is None:
        verified = parsed_vr.get("verified")

    confidence = (
        verification_out.get("confidence")
        if verification_out.get("confidence") is not None
        else verification_meta.get("verification_confidence")
    )
    if confidence is None:
        confidence = parsed_vr.get("confidence")

    return {
        "overview": {
            "trace_id": raw.get("trace_id"),
            "query": raw.get("query"),
            "session_id": trace_meta.get("session_id"),
            "status": raw.get("status"),
            "latency_ms": round(total_latency, 3),
            "final_answer": generation_out.get("answer"),
            "span_count": len(raw.get("spans") or []),
        },
        "pipeline": {
            "router": {
                "need_rag": router_out.get("need_rag", router_meta.get("need_rag")),
                "reason": router_out.get("reason") or router_out.get("route_reason"),
                "route": router_out.get("route") or router_meta.get("route"),
            },
            "memory": {
                "stm_hits": memory_out.get(
                    "stm_hits", memory_meta.get("stm_hits", 0)
                ),
                "ltm_hits": memory_out.get(
                    "ltm_hits", memory_meta.get("ltm_hits", 0)
                ),
                "memory_item_count": memory_out.get(
                    "memory_item_count",
                    memory_meta.get("memory_item_count", 0),
                ),
                "items": memory_out.get("memory_items") or [],
            },
            "query": {
                "original": query_in.get("query") or raw.get("query"),
                "rewritten_queries": rewritten,
                "sub_queries": rewritten[1:] if len(rewritten) > 1 else [],
            },
            "retrieval": {
                "strategy": retrieval_meta.get("retrieval_method")
                or retrieval_meta.get("strategy")
                or trace_meta.get("retrieval_method"),
                "queries": retrieval_in.get("queries") or [],
                "hyde_queries_count": hyde_count,
                "chunks": chunks,
            },
            "rerank": {
                "reranker": _dict(rerank.get("metadata")).get("reranker")
                or trace_meta.get("reranker"),
                "before": rerank_out.get("before_scores") or [],
                "after": rerank_out.get("after_scores") or [],
            },
            "context": {
                "count": context_out.get(
                    "final_context_count",
                    _dict(context.get("metadata")).get(
                        "final_context_count", len(context_items)
                    ),
                ),
                "grouped_by_type": _group_context(context_items),
            },
            "generation": {
                "model": generation_meta.get("model_alias"),
                "answer": generation_out.get("answer"),
                "route": generation_meta.get("route"),
            },
            "verification": {
                "verified": verified,
                "reason": verification_out.get("reason")
                or parsed_vr.get("reason"),
                "confidence": confidence,
            },
        },
    }
