"""GET /api/traces · GET /api/traces/{id}"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from rag_app.trace_curated import build_curated_trace
from rag_app.trace_service import get_trace, list_traces

router = APIRouter(tags=["traces"])


@router.get("/api/traces")
async def api_list_traces(limit: int = Query(default=50, ge=1, le=200)) -> dict:
    items = list_traces(limit=limit)
    return {"traces": items, "count": len(items)}


@router.get("/api/traces/{trace_id}")
async def api_get_trace(trace_id: str) -> dict:
    data = get_trace(trace_id)
    if data is None:
        raise HTTPException(status_code=404, detail=f"trace not found: {trace_id}")
    return {"raw": data, "curated": build_curated_trace(data)}
