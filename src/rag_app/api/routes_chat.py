"""WebSocket /ws/chat"""

from __future__ import annotations

import json

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from rag_app.chat_service import stream_chat

router = APIRouter(tags=["chat"])

_OVERRIDE_KEYS = (
    "chunk_strategy",
    "retrieval_strategy",
    "top_k",
    "temperature",
    "max_context_length",
    "expand_parent_context",
)


@router.websocket("/ws/chat")
async def ws_chat(websocket: WebSocket) -> None:
    await websocket.accept()
    try:
        while True:
            raw = await websocket.receive_text()
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                await websocket.send_json(
                    {"type": "error", "message": "invalid JSON"}
                )
                continue
            message = str(payload.get("message") or "")
            conversation_id = payload.get("conversation_id")
            if conversation_id is not None:
                conversation_id = str(conversation_id)
            overrides = {
                key: payload[key]
                for key in _OVERRIDE_KEYS
                if key in payload and payload[key] is not None
            }
            async for event in stream_chat(
                message,
                conversation_id=conversation_id or None,
                overrides=overrides or None,
            ):
                await websocket.send_json(event)
    except WebSocketDisconnect:
        return
