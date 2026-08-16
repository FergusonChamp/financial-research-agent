"""追踪接口 — Langfuse 可选落点，默认 NoOp。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable
from uuid import uuid4


@dataclass
class Span:
    name: str
    trace_id: str
    attributes: dict[str, Any] = field(default_factory=dict)
    status: str = "started"
    error: str | None = None
    _ended: bool = False

    def end(self, *, status: str = "ok", error: str | None = None) -> None:
        self.status = status
        self.error = error
        self._ended = True


@runtime_checkable
class Tracer(Protocol):
    def start_span(self, name: str, attributes: dict[str, Any] | None = None) -> Span:
        ...


class NoOpTracer:
    def start_span(self, name: str, attributes: dict[str, Any] | None = None) -> Span:
        return Span(name=name, trace_id=str(uuid4()), attributes=dict(attributes or {}))


class LangfuseTracer:
    """
    可选的 Langfuse 追踪实现。

    惰性导入 langfuse，使核心安装无需 observability 扩展。
    当 langfuse 不可用或密钥缺失时回退为 NoOp 行为。
    """

    def __init__(
        self,
        *,
        public_key: str | None = None,
        secret_key: str | None = None,
        host: str | None = None,
    ) -> None:
        self._client = None
        try:
            from langfuse import Langfuse  # type: ignore[import-untyped]

            if public_key and secret_key:
                self._client = Langfuse(
                    public_key=public_key,
                    secret_key=secret_key,
                    host=host,
                )
        except Exception:  # noqa: BLE001
            self._client = None
        self._fallback = NoOpTracer()

    def start_span(self, name: str, attributes: dict[str, Any] | None = None) -> Span:
        attrs = dict(attributes or {})
        if self._client is None:
            return self._fallback.start_span(name, attrs)
        try:
            trace = self._client.trace(name=name, metadata=attrs)
            span = Span(name=name, trace_id=str(getattr(trace, "id", uuid4())), attributes=attrs)
            span._langfuse_trace = trace  # type: ignore[attr-defined]
            return span
        except Exception:  # noqa: BLE001
            return self._fallback.start_span(name, attrs)
