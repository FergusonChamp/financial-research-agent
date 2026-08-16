"""Evidence 便捷路由（与 /api/research/{id}/evidence 等价别名）。"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

from research_api.services.research_service import get_research_service

router = APIRouter(prefix="/api/evidence", tags=["evidence"])


@router.get("/{research_id}")
async def get_evidence(research_id: str) -> dict[str, Any]:
    snap = get_research_service().get_snapshot(research_id)
    if snap is None:
        raise HTTPException(status_code=404, detail="research not found")
    return {
        "research_id": research_id,
        "evidence": snap.get("evidence") or [],
        "claims": snap.get("claims") or [],
        "indexes": snap.get("indexes") or {},
    }
