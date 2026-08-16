"""读取 JsonFileTraceStorage 目录（logs/traces）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langgraph_rag.runtime.config import RagRuntimeConfig

_REPO_ROOT = Path(__file__).resolve().parents[2]


def resolve_trace_dir(raw: str | Path | None = None) -> Path:
    if raw is not None:
        path = Path(raw)
    else:
        path = Path(RagRuntimeConfig.from_env().trace_dir)
    if not path.is_absolute():
        path = _REPO_ROOT / path
    return path


def list_traces(
    directory: str | Path | None = None,
    *,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """列出最近 traces 摘要。"""
    root = resolve_trace_dir(directory)
    if not root.is_dir():
        return []
    files = sorted(
        root.glob("trace_*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    out: list[dict[str, Any]] = []
    for path in files[: max(1, int(limit))]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        spans = data.get("spans") or []
        out.append(
            {
                "trace_id": data.get("trace_id") or path.stem.replace("trace_", ""),
                "query": data.get("query"),
                "status": data.get("status"),
                "created_at": data.get("created_at"),
                "span_count": len(spans),
                "metadata": data.get("metadata") or {},
            }
        )
    return out


def get_trace(
    trace_id: str,
    directory: str | Path | None = None,
) -> dict[str, Any] | None:
    """按 id 读取完整 TraceRecord JSON。"""
    tid = (trace_id or "").strip()
    if not tid:
        return None
    if tid.startswith("trace_"):
        tid = tid[len("trace_") :]
    root = resolve_trace_dir(directory)
    path = root / f"trace_{tid}.json"
    if not path.is_file():
        # 兼容传入完整文件名
        alt = root / f"{trace_id}.json"
        path = alt if alt.is_file() else path
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    return data
