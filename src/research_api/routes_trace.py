"""Trace 列表 / 详情（读取 JsonFileTraceStorage）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException

from research_api.services.research_service import DEFAULT_TRACE_DIR
from research_api.services.trace_projector import project_trace

router = APIRouter(prefix="/api/traces", tags=["traces"])


@router.get("")
async def list_traces(limit: int = 50) -> dict[str, Any]:
    directory = Path(DEFAULT_TRACE_DIR)
    if not directory.exists():
        return {"traces": [], "count": 0}
    files = sorted(directory.glob("trace_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    traces: list[dict[str, Any]] = []
    for path in files[: max(1, min(limit, 200))]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        traces.append(
            {
                "trace_id": data.get("trace_id"),
                "query": data.get("query"),
                "status": data.get("status"),
                "created_at": data.get("created_at"),
                "span_count": len(data.get("spans") or []),
                "metadata": data.get("metadata") or {},
            }
        )
    return {"traces": traces, "count": len(traces)}


@router.get("/{trace_id}")
async def get_trace(trace_id: str) -> dict[str, Any]:
    path = Path(DEFAULT_TRACE_DIR) / f"trace_{trace_id}.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="trace not found")
    data = json.loads(path.read_text(encoding="utf-8"))
    curated = project_trace(data)
    return {"raw": data, "curated": curated}
