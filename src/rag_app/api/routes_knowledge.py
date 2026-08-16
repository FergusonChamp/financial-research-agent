"""POST /api/knowledge/upload — 最小 md/txt 入库。"""

from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, UploadFile

from rag_app.knowledge_service import ingest_upload

router = APIRouter(tags=["knowledge"])


@router.post("/api/knowledge/upload")
async def api_knowledge_upload(file: UploadFile = File(...)) -> dict:
    raw = await file.read()
    try:
        return await ingest_upload(filename=file.filename or "upload.md", content=raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
