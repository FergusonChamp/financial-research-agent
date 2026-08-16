"""POST /api/session — 更新 会话检索参数。"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from rag_app.session_service import apply_session_payload

router = APIRouter(tags=["session"])


class SessionUpdate(BaseModel):
    chunk_strategy: str | None = None
    retrieval_strategy: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=50)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_context_length: int | None = Field(default=None, ge=100)
    expand_parent_context: bool | None = None


@router.post("/api/session")
async def api_session(body: SessionUpdate) -> dict[str, Any]:
    try:
        return apply_session_payload(body.model_dump(exclude_unset=True))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
