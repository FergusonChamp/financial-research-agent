"""Evaluation 便捷路由。"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

from research_api.services.research_service import get_research_service

router = APIRouter(prefix="/api/evaluation", tags=["evaluation"])


@router.get("/{research_id}")
async def get_evaluation(research_id: str) -> dict[str, Any]:
    snap = get_research_service().get_snapshot(research_id)
    if snap is None:
        raise HTTPException(status_code=404, detail="research not found")
    return {
        "research_id": research_id,
        "evaluation": snap.get("evaluation") or {},
        "verification": snap.get("verification"),
    }
