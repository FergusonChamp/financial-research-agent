"""会话参数更新（chunk / retrieval / top_k 等）。"""

from __future__ import annotations

from typing import Any

from rag_app.config import AppState, get_app_state
from rag_app.status_service import build_status_payload


def apply_session_payload(
    payload: dict[str, Any],
    *,
    state: AppState | None = None,
) -> dict[str, Any]:
    """应用覆盖并返回最新 status 形状的会话快照。"""
    app = state or get_app_state()
    app.apply_session_updates(payload)
    return build_status_payload(app)
