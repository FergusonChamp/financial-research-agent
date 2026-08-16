"""多轮聊天：graph.astream 事件；会话经 Memory / conversation_id。"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from typing import Any
from uuid import uuid4

from langgraph_rag.runtime.factory import create_rag_runner
from rag_app.config import AppState, get_app_state
from rag_app.websocket import events as ev

_CHUNK_CONTENT_MAX = 480


def _chunk_payload(raw: Any) -> dict[str, Any]:
    if hasattr(raw, "model_dump"):
        data = raw.model_dump()
    elif isinstance(raw, dict):
        data = raw
    else:
        data = {
            "content": getattr(raw, "content", None),
            "score": getattr(raw, "score", None),
            "metadata": getattr(raw, "metadata", None) or {},
        }
    meta = data.get("metadata") or {}
    if not isinstance(meta, dict):
        meta = {}
    content = data.get("content") or ""
    content = str(content)
    if len(content) > _CHUNK_CONTENT_MAX:
        content = content[:_CHUNK_CONTENT_MAX] + "…"
    source = (
        meta.get("source_path")
        or meta.get("source")
        or data.get("chunk_id")
        or ""
    )
    score = data.get("score")
    try:
        score_f = float(score) if score is not None else 0.0
    except (TypeError, ValueError):
        score_f = 0.0
    return {"source": str(source), "score": score_f, "content": content}


async def stream_chat(
    message: str,
    *,
    conversation_id: str | None = None,
    state: AppState | None = None,
    runner: Any | None = None,
    overrides: dict[str, Any] | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """产出 WebSocket 事件字典。"""
    app = state or get_app_state()
    msg = (message or "").strip()
    if not msg:
        yield ev.error_event("message 不能为空")
        return

    try:
        if overrides:
            app.apply_session_updates(overrides)
        app.ensure_default_collection()
        cfg = app.build_rag_config()
        # Trace Viewer 需要落盘
        if not cfg.trace_enabled:
            cfg = cfg.model_copy(update={"trace_enabled": True})
    except Exception as exc:  # noqa: BLE001
        yield ev.error_event(str(exc))
        return

    cid = conversation_id or str(uuid4())
    history = list(app.conversations.get(cid) or [])
    yield ev.conversation_event(cid)
    history.append({"role": "user", "content": msg})

    try:
        rag_runner = runner or create_rag_runner(
            cfg,
            conversation_memory=app.conversation_memory,
        )
        graph = rag_runner._graph  # noqa: SLF001 — 复用已 compile 图
    except Exception as exc:  # noqa: BLE001
        yield ev.error_event(str(exc))
        return

    answer: str | None = None
    collector = getattr(rag_runner, "_collector", None)
    storage = getattr(rag_runner, "_storage", None)
    run_meta = dict(getattr(rag_runner, "_run_metadata", None) or {})
    run_meta["session_id"] = cid

    if collector is not None:
        collector.start_trace(msg, metadata=run_meta)

    initial = {
        "query": msg,
        "metadata": {"session_id": cid, "conversation_id": cid},
    }

    try:
        # stream_mode=updates 仅在节点完成后推送；duration 为相对上一事件的墙钟间隔，
        # 精确耗时以 Trace span.duration_ms 为准。
        last_tick = time.perf_counter()
        async for update in graph.astream(initial, stream_mode="updates"):
            if not isinstance(update, dict):
                continue
            now = time.perf_counter()
            for node, payload in update.items():
                yield ev.node_start(node)
                duration = max(0.0, (now - last_tick) * 1000.0)
                yield ev.node_end(node, duration)
                last_tick = now

                # sources 优先用 rerank 后结果
                if node in {"retrieval", "rerank"} and isinstance(payload, dict):
                    chunks = payload.get("retrieved_chunks") or []
                    if chunks:
                        yield ev.retrieval_event(
                            [_chunk_payload(c) for c in chunks]
                        )
                if node == "verification" and isinstance(payload, dict):
                    yield {
                        "type": "verification",
                        "verified": payload.get("verified"),
                        "verification_result": payload.get("verification_result"),
                    }
                if node in {"generation", "direct_answer"} and isinstance(
                    payload, dict
                ):
                    raw_ans = payload.get("answer")
                    if raw_ans is not None:
                        answer = str(raw_ans)
                        yield ev.generation_event(answer)

        if answer is None:
            yield ev.error_event("图执行完成但未产生 answer（未二次 ainvoke，避免双跑）")
            if collector is not None:
                try:
                    trace = collector.end_trace(
                        status="error", error="missing_answer"
                    )
                    if storage is not None:
                        storage.save(trace)
                    if hasattr(rag_runner, "last_trace"):
                        rag_runner.last_trace = trace
                except Exception:  # noqa: BLE001
                    pass
            return

        if collector is not None:
            trace = collector.end_trace(status="ok")
            if storage is not None:
                storage.save(trace)
            if hasattr(rag_runner, "last_trace"):
                rag_runner.last_trace = trace
    except Exception as exc:  # noqa: BLE001
        if collector is not None:
            try:
                trace = collector.end_trace(status="error", error=str(exc))
                if storage is not None:
                    storage.save(trace)
                if hasattr(rag_runner, "last_trace"):
                    rag_runner.last_trace = trace
            except Exception:  # noqa: BLE001
                pass
        yield ev.error_event(str(exc))
        return

    if answer:
        history.append({"role": "assistant", "content": answer})
    app.conversations[cid] = history
    trace_id = None
    last = getattr(rag_runner, "last_trace", None)
    if last is not None:
        trace_id = getattr(last, "trace_id", None) or getattr(last, "id", None)
    yield ev.done_event(
        conversation_id=cid,
        trace_id=str(trace_id) if trace_id else None,
    )
