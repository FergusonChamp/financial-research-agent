"""研究运行服务：唯一调用 financial_agent.runner.run_research。"""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import Any

from financial_agent.memory.research_memory import ResearchMemoryStore
from financial_agent.runner import ResearchRunResult, run_research
from research_api.services.debug_projector import project_debug
from research_api.services.state_projector import project_snapshot
from research_api.services.trace_projector import (
    TraceRepository,
    project_graph_and_timeline,
)
from research_api.store.run_store import RunStore, get_run_store
from research_api.store.session_store import SessionStore, get_session_store

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TRACE_DIR = ROOT / "traces"


class ResearchService:
    """启动研究并维护 Snapshot / Session。"""

    def __init__(
        self,
        store: RunStore | None = None,
        *,
        session_store: SessionStore | None = None,
        trace_dir: Path = DEFAULT_TRACE_DIR,
    ) -> None:
        self.store = store or get_run_store()
        self.sessions = session_store or get_session_store()
        self.trace_dir = trace_dir
        self.traces = TraceRepository(trace_dir)

    async def start_research(
        self,
        query: str,
        *,
        session_id: str | None = None,
        workspace_id: str = "default",
        user_id: str = "workspace",
    ) -> dict[str, Any]:
        session = self.sessions.get_or_create(
            session_id=session_id,
            workspace_id=workspace_id,
            user_id=user_id,
        )
        record = self.store.create(query)
        prior = list(session.chat_turns)
        snapshot = project_snapshot(
            research_id=record.research_id,
            query=query,
            status="queued",
            status_message="Queued...",
            state={},
            prior_chat_turns=prior,
            session_id=session.session_id,
        )
        await self.store.update(
            record.research_id,
            status="queued",
            status_message="Queued...",
            snapshot=snapshot,
        )
        thread = threading.Thread(
            target=lambda: asyncio.run(
                self._run(
                    record.research_id,
                    query,
                    session_id=session.session_id,
                    user_id=user_id,
                )
            ),
            name=f"research-{record.research_id[:8]}",
            daemon=True,
        )
        thread.start()
        return {
            "research_id": record.research_id,
            "session_id": session.session_id,
            "trace_id": None,
            "status": "queued",
        }

    def get_snapshot(self, research_id: str) -> dict[str, Any] | None:
        record = self.store.get(research_id)
        if record is None:
            return None
        return record.snapshot or None

    def get_debug(self, research_id: str) -> dict[str, Any] | None:
        record = self.store.get(research_id)
        if record is None:
            return None
        trace_record = None
        if record.trace_id:
            trace_record = self.traces.get(record.trace_id)
        return project_debug(
            research_id=research_id,
            state=record.state or {},
            trace_record=trace_record,
            llm_calls=(record.state or {}).get("metadata", {}).get("llm_calls"),
        )

    def get_trace(self, research_id: str) -> dict[str, Any] | None:
        record = self.store.get(research_id)
        if record is None:
            return None
        snap = record.snapshot or {}
        if record.trace_id:
            disk = self.traces.get(record.trace_id)
            if disk is not None:
                curated = project_graph_and_timeline(
                    state=record.state or {},
                    trace_record=disk,
                    run_status=record.status,
                )
                return {
                    "research_id": research_id,
                    "trace_id": record.trace_id,
                    "timeline": curated.get("timeline") or [],
                    "graph": curated.get("graph"),
                    "plan": snap.get("plan"),
                    "status": record.status,
                    "overview": curated.get("overview"),
                }
        return {
            "research_id": research_id,
            "trace_id": record.trace_id,
            "timeline": snap.get("timeline") or [],
            "graph": snap.get("graph"),
            "plan": snap.get("plan"),
            "status": record.status,
        }

    async def _run(
        self,
        research_id: str,
        query: str,
        *,
        session_id: str,
        user_id: str,
    ) -> None:
        store = self.store
        session = self.sessions.get_or_create(session_id=session_id, user_id=user_id)
        prior_turns = list(session.chat_turns)
        memory = ResearchMemoryStore.from_summary(session.memory)
        seed_entity = dict(session.last_entity or {}) or None
        prior_messages = [
            {"role": "user", "content": str((t.get("payload") or {}).get("text") or "")}
            for t in prior_turns
            if t.get("role") == "user" and (t.get("payload") or {}).get("text")
        ][-6:]

        await store.update(
            research_id,
            status="running",
            status_message="Agent is researching...",
        )
        await store.emit(
            research_id,
            {"type": "status", "status": "running", "message": "Agent is researching..."},
        )

        loop = asyncio.get_running_loop()

        def progress_sink(event: dict[str, Any]) -> None:
            asyncio.run_coroutine_threadsafe(
                self._on_progress(
                    research_id, query, event, session_id=session_id, prior_turns=prior_turns
                ),
                loop,
            )

        try:
            result: ResearchRunResult = await run_research(
                query,
                save_trace=True,
                print_metrics=False,
                progress_sink=progress_sink,
                session_id=session_id,
                user_id=user_id,
                trace_dir=self.trace_dir,
                memory=memory,
                prior_messages=prior_messages,
                seed_entity=seed_entity,
            )
            await self._finalize(
                research_id,
                query,
                result,
                session_id=session_id,
                prior_turns=prior_turns,
            )
        except Exception as exc:  # noqa: BLE001
            snapshot = project_snapshot(
                research_id=research_id,
                query=query,
                status="failed",
                status_message=str(exc),
                state={},
                prior_chat_turns=prior_turns,
                session_id=session_id,
            )
            await store.update(
                research_id,
                status="failed",
                status_message=str(exc),
                error=str(exc),
                snapshot=snapshot,
            )
            await store.emit(
                research_id,
                {"type": "error", "message": str(exc), "snapshot": snapshot},
            )

    async def _on_progress(
        self,
        research_id: str,
        query: str,
        event: dict[str, Any],
        *,
        session_id: str,
        prior_turns: list[dict[str, Any]],
    ) -> None:
        etype = str(event.get("type") or "")
        state = event.get("state") if isinstance(event.get("state"), dict) else None
        if etype == "node_end" and state is not None:
            msg = f"Running {event.get('node')}..."
            node = str(event.get("node") or "")
            if node == "execute_task":
                msg = "Executing research tasks..."
            elif node == "resolve_intent_entity":
                msg = "Resolving intent and building plan..."
            elif node == "finalize_direct_answer":
                msg = "Finalizing direct answer..."
            elif node == "generate_report":
                msg = "Drafting investment report..."
            elif node == "verify_report":
                msg = "Checking citations..."
            elif node == "quality_gate":
                msg = "Evaluating research quality..."
            curated = project_graph_and_timeline(
                state=state,
                trace_record=None,
                run_status="running",
            )
            snapshot = project_snapshot(
                research_id=research_id,
                query=query,
                status="running",
                status_message=msg,
                state=state,
                trace_id=str(event.get("trace_id") or state.get("trace_id") or ""),
                timeline=curated.get("timeline"),
                graph_override=curated.get("graph"),
                prior_chat_turns=prior_turns,
                session_id=session_id,
            )
            await self.store.update(
                research_id,
                status="running",
                status_message=msg,
                state=state,
                snapshot=snapshot,
                trace_id=snapshot.get("trace_id"),
            )
            await self.store.emit(
                research_id,
                {
                    "type": "node_end",
                    "node": event.get("node"),
                    "message": msg,
                    "snapshot": snapshot,
                },
            )
        elif etype == "node_start" and state is not None:
            # 细粒度 running 提示
            await self.store.emit(
                research_id,
                {
                    "type": "node_start",
                    "node": event.get("node"),
                    "message": f"Starting {event.get('node')}...",
                },
            )
        elif etype == "status":
            await self.store.emit(research_id, event)

    async def _finalize(
        self,
        research_id: str,
        query: str,
        result: ResearchRunResult,
        *,
        session_id: str,
        prior_turns: list[dict[str, Any]],
    ) -> None:
        state = dict(result.state or {})
        status = result.status
        curated = project_graph_and_timeline(
            state=state,
            trace_record=result.trace_record,
            run_status=status,
        )
        status_message = {
            "completed": "Research completed",
            "degraded": "Research degraded: insufficient evidence or verification failed",
            "failed": result.error or "Research failed",
        }.get(status, status)
        snapshot = project_snapshot(
            research_id=research_id,
            query=query,
            status=status,
            status_message=status_message,
            state=state,
            trace_id=state.get("trace_id")
            or (result.trace_record.trace_id if result.trace_record else ""),
            metrics=result.metrics,
            timeline=curated.get("timeline"),
            graph_override=curated.get("graph"),
            node_details=curated.get("node_details"),
            prior_chat_turns=prior_turns,
            session_id=session_id,
        )
        await self.store.update(
            research_id,
            status=status,
            status_message=status_message,
            state=state,
            snapshot=snapshot,
            metrics=result.metrics,
            trace_id=snapshot.get("trace_id"),
            error=result.error,
        )

        # 持久化 session memory + chat turns
        # 仅在实体有效且本轮无 entity_error 时更新 last_entity，避免代词失败清空会话公司
        mem = ((state.get("context") or {}).get("memory_context") or {})
        entity = dict(state.get("entity") or {})
        from financial_agent.planner.entity_resolve import seed_entity_usable

        update_fields: dict[str, Any] = {
            "memory": mem,
            "last_research_id": research_id,
            "last_report_summary": (state.get("report") or {}).get("executive_summary"),
        }
        if seed_entity_usable(entity) and not state.get("entity_error"):
            update_fields["last_entity"] = entity
        self.sessions.update(session_id, **update_fields)
        # 追加本轮 chat（snapshot 的 current 部分）
        new_turns = (snapshot.get("chat") or {}).get("turns") or []
        # 只追加本轮增量：从 prior 长度之后
        for turn in new_turns[len(prior_turns) :]:
            self.sessions.append_turn(session_id, turn)

        await self.store.emit(
            research_id,
            {
                "type": "evaluation_ready",
                "evaluation": snapshot.get("evaluation"),
            },
        )
        await self.store.emit(
            research_id,
            {
                "type": "done" if status != "failed" else "error",
                "trace_id": snapshot.get("trace_id"),
                "message": result.error,
                "snapshot": snapshot,
                "status": status,
            },
        )


_SERVICE: ResearchService | None = None


def get_research_service() -> ResearchService:
    global _SERVICE
    if _SERVICE is None:
        _SERVICE = ResearchService()
    return _SERVICE
