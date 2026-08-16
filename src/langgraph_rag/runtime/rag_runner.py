"""RAGRunner：对已 compile 的 LangGraph 做 query → answer。"""

from __future__ import annotations

from typing import Any

from agent_base.tracing import JsonFileTraceStorage, TraceCollector, TraceRecord


class RAGRunner:
    """薄封装：ainvoke({"query"}) → answer 字符串；可选内部 tracing。"""

    def __init__(
        self,
        graph: Any,
        *,
        collector: TraceCollector | None = None,
        storage: JsonFileTraceStorage | None = None,
        run_metadata: dict[str, Any] | None = None,
    ) -> None:
        self._graph = graph
        self._collector = collector
        self._storage = storage
        self._run_metadata = dict(run_metadata or {})
        self.last_trace: TraceRecord | None = None
        self.last_result: dict[str, Any] | None = None

    async def run(
        self,
        query: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        if query is None or not str(query).strip():
            raise ValueError("query 不能为空")
        q = str(query).strip()
        state: dict[str, Any] = {"query": q}
        if metadata:
            state["metadata"] = dict(metadata)

        if self._collector is None:
            result = await self._graph.ainvoke(state)
            self.last_result = dict(result) if isinstance(result, dict) else None
            answer = result.get("answer")
            if answer is None:
                raise RuntimeError("图执行未产生 answer")
            return str(answer)

        self._collector.start_trace(q, metadata=dict(self._run_metadata))
        try:
            result = await self._graph.ainvoke(state)
            self.last_result = dict(result) if isinstance(result, dict) else None
            answer = result.get("answer")
            if answer is None:
                raise RuntimeError("图执行未产生 answer")
            trace = self._collector.end_trace(status="ok")
            # 补充 pipeline 级字段到 trace.metadata（不改 Trace schema）
            items = result.get("context_items") or []
            trace.metadata["final_context_count"] = len(items)
            for key in (
                "chunk_strategy",
                "retrieval_method",
                "reranker",
            ):
                if key in self._run_metadata:
                    trace.metadata[key] = self._run_metadata[key]
            for span in trace.spans:
                if span.name == "verification" and isinstance(span.metadata, dict):
                    conf = span.metadata.get("verification_confidence")
                    if conf is not None:
                        trace.metadata["verification_confidence"] = conf
            self.last_trace = trace
            if self._storage is not None:
                self._storage.save(trace)
            return str(answer)
        except Exception as exc:
            try:
                trace = self._collector.end_trace(status="error", error=str(exc))
                self.last_trace = trace
                if self._storage is not None:
                    self._storage.save(trace)
            except Exception:  # noqa: BLE001 — 落盘失败不影响原始异常
                pass
            raise
