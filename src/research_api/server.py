"""Research Workspace FastAPI 入口。"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from research_api.routes_evaluation import router as evaluation_router
from research_api.routes_evidence import router as evidence_router
from research_api.routes_research import router as research_router
from research_api.routes_trace import router as traces_router
from research_api.ws_research import router as ws_router

FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"

app = FastAPI(
    title="Financial Research Workspace",
    version="0.1.0",
    description="AI-powered Investment Research Workspace API adapter",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(research_router)
app.include_router(traces_router)
app.include_router(evidence_router)
app.include_router(evaluation_router)
app.include_router(ws_router)


@app.get("/api/health")
async def health() -> dict:
    return {"ok": True, "service": "research-workspace"}


if FRONTEND_DIST.exists():
    assets = FRONTEND_DIST / "assets"
    if assets.exists():
        app.mount("/assets", StaticFiles(directory=assets), name="assets")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(FRONTEND_DIST / "index.html")

    @app.get("/favicon.svg")
    async def favicon() -> FileResponse:
        path = FRONTEND_DIST / "favicon.svg"
        if not path.exists():
            raise HTTPException(status_code=404)
        return FileResponse(path)
