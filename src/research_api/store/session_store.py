"""会话级 STM/LTM：跨 research run 复用 Memory 与聊天轮次。"""

from __future__ import annotations

import json
import threading
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SESSION_DIR = ROOT / ".data" / "sessions"


@dataclass
class SessionRecord:
    session_id: str
    workspace_id: str = "default"
    user_id: str = "workspace"
    memory: dict[str, Any] = field(default_factory=dict)
    chat_turns: list[dict[str, Any]] = field(default_factory=list)
    last_entity: dict[str, Any] = field(default_factory=dict)
    last_report_summary: str | None = None
    last_research_id: str | None = None
    message_summaries: list[str] = field(default_factory=list)


class SessionStore:
    """JSON 文件持久化 SessionStore（开发默认；生产可换 Redis）。"""

    def __init__(self, root: Path = DEFAULT_SESSION_DIR) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._cache: dict[str, SessionRecord] = {}

    def _path(self, session_id: str) -> Path:
        safe = "".join(c for c in session_id if c.isalnum() or c in "-_")
        return self.root / f"{safe}.json"

    def get_or_create(
        self,
        *,
        session_id: str | None = None,
        workspace_id: str = "default",
        user_id: str = "workspace",
    ) -> SessionRecord:
        sid = session_id or str(uuid4())
        with self._lock:
            if sid in self._cache:
                return self._cache[sid]
            path = self._path(sid)
            if path.exists():
                data = json.loads(path.read_text(encoding="utf-8"))
                rec = SessionRecord(
                    session_id=data.get("session_id") or sid,
                    workspace_id=data.get("workspace_id") or workspace_id,
                    user_id=data.get("user_id") or user_id,
                    memory=dict(data.get("memory") or {}),
                    chat_turns=list(data.get("chat_turns") or []),
                    last_entity=dict(data.get("last_entity") or {}),
                    last_report_summary=data.get("last_report_summary"),
                    last_research_id=data.get("last_research_id"),
                    message_summaries=list(data.get("message_summaries") or []),
                )
                self._cache[sid] = rec
                return rec
            rec = SessionRecord(
                session_id=sid, workspace_id=workspace_id, user_id=user_id
            )
            self._cache[sid] = rec
            self._persist(rec)
            return rec

    def get(self, session_id: str) -> SessionRecord | None:
        with self._lock:
            if session_id in self._cache:
                return self._cache[session_id]
            path = self._path(session_id)
            if not path.exists():
                return None
            return self.get_or_create(session_id=session_id)

    def update(self, session_id: str, **fields: Any) -> SessionRecord | None:
        with self._lock:
            rec = self.get(session_id)
            if rec is None:
                return None
            for k, v in fields.items():
                if hasattr(rec, k) and not k.startswith("_"):
                    if k in {"memory", "last_entity"} and isinstance(v, dict):
                        setattr(rec, k, deepcopy(v))
                    elif k in {"chat_turns", "message_summaries"} and isinstance(v, list):
                        setattr(rec, k, list(v))
                    else:
                        setattr(rec, k, v)
            self._persist(rec)
            return rec

    def append_turn(self, session_id: str, turn: dict[str, Any]) -> None:
        with self._lock:
            rec = self.get(session_id)
            if rec is None:
                return
            rec.chat_turns.append(deepcopy(turn))
            # 控制长度
            if len(rec.chat_turns) > 40:
                rec.chat_turns = rec.chat_turns[-40:]
            self._persist(rec)

    def apply_memory_summary(self, session_id: str, summary: dict[str, Any]) -> None:
        self.update(session_id, memory=summary)

    def _persist(self, rec: SessionRecord) -> None:
        path = self._path(rec.session_id)
        path.write_text(
            json.dumps(asdict(rec), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


_SESSION_STORE: SessionStore | None = None
_SESSION_LOCK = threading.Lock()


def get_session_store() -> SessionStore:
    global _SESSION_STORE
    with _SESSION_LOCK:
        if _SESSION_STORE is None:
            _SESSION_STORE = SessionStore()
        return _SESSION_STORE
