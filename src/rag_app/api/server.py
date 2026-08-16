"""FastAPI — LangGraph RAG."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from rag_app.api.routes_chat import router as chat_router
from rag_app.api.routes_knowledge import router as knowledge_router
from rag_app.api.routes_session import router as session_router
from rag_app.api.routes_traces import router as traces_router
from rag_app.evaluation_service import load_evaluation_summary
from rag_app.status_service import build_status_payload

FRONTEND_DIR = Path(__file__).resolve().parents[1] / "frontend"

app = FastAPI(
    title="LangGraph RAG",
    version="0.3.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(chat_router)
app.include_router(session_router)
app.include_router(traces_router)
app.include_router(knowledge_router)


@app.get("/api/status")
async def api_status() -> dict:
    return build_status_payload()


@app.get("/api/evaluation")
async def api_evaluation() -> dict:
    return load_evaluation_summary()


def _page(name: str) -> FileResponse:
    return FileResponse(FRONTEND_DIR / name)


@app.get("/")
async def page_home() -> FileResponse:
    return _page("index.html")


@app.get("/evaluation")
async def page_evaluation() -> FileResponse:
    return _page("evaluation.html")


@app.get("/traces")
async def page_traces() -> FileResponse:
    return _page("traces.html")


@app.get("/knowledge")
async def page_knowledge() -> FileResponse:
    return _page("knowledge.html")


app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")
