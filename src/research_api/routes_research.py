"""研究 REST API。"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from research_api.services.research_service import get_research_service
from research_api.store.run_store import get_run_store

router = APIRouter(prefix="/api/research", tags=["research"])


class StartResearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    period: str | None = None
    session_id: str | None = None
    workspace_id: str | None = None
    user_id: str | None = None


@router.post("")
async def start_research(body: StartResearchRequest) -> dict[str, Any]:
    service = get_research_service()
    query = body.query.strip()
    if body.period:
        query = f"{query}（分析期间：{body.period}"
    return await service.start_research(
        query,
        session_id=body.session_id,
        workspace_id=body.workspace_id or "default",
        user_id=body.user_id or "workspace",
    )


@router.get("/{research_id}")
async def get_research(research_id: str) -> dict[str, Any]:
    service = get_research_service()
    snap = service.get_snapshot(research_id)
    if snap is None:
        raise HTTPException(status_code=404, detail="research not found")
    return snap


@router.get("/{research_id}/trace")
async def get_research_trace(research_id: str) -> dict[str, Any]:
    service = get_research_service()
    payload = service.get_trace(research_id)
    if payload is None:
        raise HTTPException(status_code=404, detail="research not found")
    return payload


@router.get("/{research_id}/evidence")
async def get_research_evidence(research_id: str) -> dict[str, Any]:
    snap = _require_snapshot(research_id)
    return {
        "research_id": research_id,
        "evidence": snap.get("evidence") or [],
        "claims": snap.get("claims") or [],
        "indexes": snap.get("indexes") or {},
    }


@router.get("/{research_id}/calculations")
async def get_research_calculations(research_id: str) -> dict[str, Any]:
    snap = _require_snapshot(research_id)
    return {
        "research_id": research_id,
        "calculations": snap.get("calculations") or [],
        "indexes": {
            "calculation_to_claims": (snap.get("indexes") or {}).get(
                "calculation_to_claims", {}
            ),
        },
    }


@router.get("/{research_id}/evaluation")
async def get_research_evaluation(research_id: str) -> dict[str, Any]:
    snap = _require_snapshot(research_id)
    return {
        "research_id": research_id,
        "evaluation": snap.get("evaluation") or {},
        "verification": snap.get("verification"),
    }


@router.get("/{research_id}/report")
async def get_research_report(research_id: str) -> dict[str, Any]:
    snap = _require_snapshot(research_id)
    return {
        "research_id": research_id,
        "report": snap.get("report"),
        "summary": snap.get("summary"),
        "claims": snap.get("claims") or [],
    }


@router.get("/{research_id}/debug")
async def get_research_debug(research_id: str) -> dict[str, Any]:
    service = get_research_service()
    payload = service.get_debug(research_id)
    if payload is None:
        raise HTTPException(status_code=404, detail="research not found")
    return payload


def _require_snapshot(research_id: str) -> dict[str, Any]:
    service = get_research_service()
    snap = service.get_snapshot(research_id)
    if snap is None:
        raise HTTPException(status_code=404, detail="research not found")
    return snap
