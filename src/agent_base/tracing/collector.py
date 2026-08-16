"""TraceCollector：进程内收集 Trace / Span（支持 context manager）。"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from agent_base.tracing.models import SpanRecord, TraceRecord


def _utcnow() -> datetime:
    return datetime.now(UTC)


class TraceCollector:
    """收集一次请求的 spans；不绑定编排框架。"""

    def __init__(self) -> None:
        self._trace: TraceRecord | None = None
        self._span_stack: list[SpanRecord] = []

    @property
    def current_trace(self) -> TraceRecord | None:
        return self._trace

    def start_trace(
        self,
        query: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> TraceRecord:
        """开始新 trace；若已有未结束的 trace 则覆盖。"""
        self._span_stack.clear()
        self._trace = TraceRecord(
            query=str(query),
            status="running",
            metadata=dict(metadata or {}),
        )
        return self._trace

    def end_trace(self, *, status: str = "ok", error: str | None = None) -> TraceRecord:
        """结束当前 trace 并返回记录。"""
        if self._trace is None:
            raise RuntimeError("没有进行中的 trace，请先 start_trace")
        while self._span_stack:
            self.end_span(status="error" if status != "ok" else "ok")
        self._trace.status = status
        if error is not None:
            self._trace.error = error
        return self._trace

    def start_span(
        self,
        name: str,
        *,
        input: Any | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> SpanRecord:
        if self._trace is None:
            raise RuntimeError("没有进行中的 trace，请先 start_trace")
        parent_id = self._span_stack[-1].span_id if self._span_stack else None
        span = SpanRecord(
            span_id=str(uuid4()),
            parent_id=parent_id,
            name=name,
            start_time=_utcnow(),
            input=input,
            metadata=dict(metadata or {}),
            status="running",
        )
        self._span_stack.append(span)
        self._trace.spans.append(span)
        return span

    def end_span(
        self,
        *,
        output: Any | None = None,
        status: str = "ok",
        error: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> SpanRecord:
        if not self._span_stack:
            raise RuntimeError("没有进行中的 span")
        span = self._span_stack.pop()
        span.end_time = _utcnow()
        if span.start_time is not None:
            span.duration_ms = (
                span.end_time - span.start_time
            ).total_seconds() * 1000.0
        if output is not None:
            span.output = output
        span.status = status
        if error is not None:
            span.error = error
        if metadata:
            span.metadata.update(metadata)
        return span

    def record_event(
        self,
        name: str,
        *,
        data: Any | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> SpanRecord:
        """记录瞬时事件（零时长 span）。"""
        self.start_span(name, input=data, metadata=metadata)
        return self.end_span(output=data, status="ok")

    @contextmanager
    def span(
        self,
        name: str,
        *,
        input: Any | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Generator[SpanRecord, None, None]:
        """自动记录 start/end/duration；异常时标记 error 并重新抛出。"""
        span = self.start_span(name, input=input, metadata=metadata)
        try:
            yield span
        except Exception as exc:
            self.end_span(status="error", error=str(exc))
            raise
        else:
            if self._span_stack and self._span_stack[-1] is span:
                self.end_span(
                    output=span.output,
                    status="ok" if span.status == "running" else span.status,
                    error=span.error,
                )
