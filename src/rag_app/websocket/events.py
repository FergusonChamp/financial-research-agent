"""WebSocket / HTTP 事件载荷 helpers。"""

from __future__ import annotations

from typing import Any

from rag_app.config import NODE_LABELS


def event(type_: str, **payload: Any) -> dict[str, Any]:
    return {"type": type_, **payload}


def node_start(node: str) -> dict[str, Any]:
    return event(
        "node_start",
        node=node,
        label=NODE_LABELS.get(node, node),
    )


def node_end(node: str, duration_ms: float) -> dict[str, Any]:
    return event(
        "node_end",
        node=node,
        label=NODE_LABELS.get(node, node),
        duration=round(duration_ms),
    )


def retrieval_event(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    return event("retrieval", chunks=chunks)


def generation_event(text: str) -> dict[str, Any]:
    return event("generation", text=text)


def done_event(
    *,
    conversation_id: str | None = None,
    trace_id: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"type": "done"}
    if conversation_id:
        payload["conversation_id"] = conversation_id
    if trace_id:
        payload["trace_id"] = trace_id
    return payload


def error_event(message: str) -> dict[str, Any]:
    return event("error", message=message)


def conversation_event(conversation_id: str) -> dict[str, Any]:
    return event("conversation", conversation_id=conversation_id)
