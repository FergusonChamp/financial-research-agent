"""WebSocket 的 ws/research 实时事件流。"""

from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from research_api.services.research_service import get_research_service
from research_api.store.run_store import get_run_store

router = APIRouter(tags=["websocket"])


@router.websocket("/ws/research")
async def ws_research(websocket: WebSocket) -> None:
    await websocket.accept()
    store = get_run_store()
    service = get_research_service()
    q = None
    research_id: str | None = None
    try:
        research_id = websocket.query_params.get("id")
        if not research_id:
            raw = await asyncio.wait_for(websocket.receive_text(), timeout=30.0)
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                await websocket.send_json({"type": "error", "message": "invalid JSON"})
                await websocket.close()
                return
            research_id = str(payload.get("research_id") or payload.get("id") or "")
            if payload.get("query") and not research_id:
                started = await service.start_research(str(payload["query"]))
                research_id = started["research_id"]
                await websocket.send_json({"type": "started", **started})

        if not research_id:
            await websocket.send_json({"type": "error", "message": "research_id required"})
            await websocket.close()
            return

        record = store.get(research_id)
        if record is None:
            await websocket.send_json({"type": "error", "message": "research not found"})
            await websocket.close()
            return

        if record.snapshot:
            await websocket.send_json({"type": "snapshot", "snapshot": record.snapshot})

        # 若已结束，推送终态事件后保持短连接
        if record.status in {"completed", "degraded", "failed"}:
            await websocket.send_json(
                {
                    "type": "done" if record.status != "failed" else "error",
                    "status": record.status,
                    "trace_id": record.trace_id,
                    "message": record.error,
                    "snapshot": record.snapshot,
                }
            )

        q = store.subscribe(research_id)
        if q is None:
            await websocket.send_json({"type": "error", "message": "subscribe failed"})
            return

        while True:
            try:
                event = await asyncio.wait_for(q.get(), timeout=25.0)
            except asyncio.TimeoutError:
                try:
                    await websocket.send_json({"type": "ping"})
                except Exception:  # noqa: BLE001
                    break
                continue
            await websocket.send_json(event)
    except WebSocketDisconnect:
        return
    except asyncio.TimeoutError:
        await websocket.send_json({"type": "error", "message": "subscribe timeout"})
    finally:
        if research_id and q is not None:
            store.unsubscribe(research_id, q)
