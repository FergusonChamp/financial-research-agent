"""ModelRouter.achat 写入 llm:achat Trace span，并对限流类错误短暂重试。"""

from __future__ import annotations

import asyncio
import time
from contextvars import ContextVar
from typing import Any

from agent_base.llm.types import ChatMessage, ChatResult
from agent_base.tracing import TraceCollector

_current_llm_node: ContextVar[str] = ContextVar("current_llm_node", default="unknown")
# 429 / 限流可重试；403 Forbidden 多为鉴权/权限硬失败，重试无益
_RETRYABLE_MARKERS = ("429", "rate limit", "too many requests", "quota", "throttl")
_HARD_FAIL_MARKERS = ("403", "forbidden", "unauthorized", "401", "invalid_api_key")


def set_llm_node(node: str):
    """设置当前 LLM 所属图节点名。"""
    return _current_llm_node.set(node)


def reset_llm_node(token) -> None:
    _current_llm_node.reset(token)


def get_llm_node() -> str:
    return _current_llm_node.get()


def _usage_dict(result: Any) -> dict[str, Any]:
    if result is None:
        return {}
    usage = getattr(result, "usage", None)
    if isinstance(usage, dict):
        return {
            "prompt_tokens": usage.get("prompt_tokens") or usage.get("input_tokens"),
            "completion_tokens": usage.get("completion_tokens")
            or usage.get("output_tokens"),
            "total_tokens": usage.get("total_tokens"),
        }
    return {}


def _summarize_messages(messages: list[Any], limit: int = 400) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for msg in messages[:6]:
        role = getattr(msg, "role", None) or (
            msg.get("role") if isinstance(msg, dict) else "user"
        )
        content = getattr(msg, "content", None)
        if content is None and isinstance(msg, dict):
            content = msg.get("content")
        text = " ".join(str(content or "").split())
        if len(text) > limit:
            text = text[: limit - 1] + "?"
        out.append({"role": str(getattr(role, "value", role)), "content": text})
    return out


class TracedModelRouter:
    """包装 ModelRouter / ResilientModelRouter，记录 llm:achat spans。"""

    def __init__(
        self,
        inner: Any,
        *,
        trace: TraceCollector | None,
        provider: str = "deepseek",
        model_alias: str = "chat.default",
        default_model: str = "deepseek-v4-pro",
    ) -> None:
        self.inner = inner
        self.trace = trace
        self.provider = provider
        self.model_alias = model_alias
        self.default_model = default_model
        self.llm_calls: list[dict[str, Any]] = []

    @staticmethod
    def _is_retryable_error(exc: BaseException) -> bool:
        text = str(exc).lower()
        if any(m in text for m in _HARD_FAIL_MARKERS):
            return False
        return any(m in text for m in _RETRYABLE_MARKERS)

    async def _achat_with_retry(
        self, alias: str, messages: list[ChatMessage], **kwargs: Any
    ) -> ChatResult:
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                return await self.inner.achat(alias, messages, **kwargs)
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if not self._is_retryable_error(exc) or attempt >= 2:
                    raise
                await asyncio.sleep(0.8 * (attempt + 1))
        assert last_exc is not None
        raise last_exc

    async def achat(
        self, alias: str, messages: list[ChatMessage], **kwargs: Any
    ) -> ChatResult:
        node = get_llm_node()
        meta = {
            "model_alias": alias or self.model_alias,
            "node": node,
            "provider": self.provider,
        }
        t0 = time.perf_counter()
        if self.trace is None or self.trace.current_trace is None:
            try:
                result = await self._achat_with_retry(alias, messages, **kwargs)
            except Exception as exc:  # noqa: BLE001
                self._record_call(
                    None,
                    alias=alias,
                    node=node,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    error=str(exc),
                )
                raise
            self._record_call(
                result,
                alias=alias,
                node=node,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            return result

        with self.trace.span(
            "llm:achat",
            input={
                "model_alias": alias,
                "node": node,
                "messages": _summarize_messages(messages),
            },
            metadata=meta,
        ) as span:
            try:
                result = await self._achat_with_retry(alias, messages, **kwargs)
            except Exception as exc:  # noqa: BLE001
                latency = (time.perf_counter() - t0) * 1000.0
                span.output = {
                    "success": False,
                    "error": str(exc),
                    "llm_http_error": True,
                }
                span.metadata.update(
                    {
                        "model": self.default_model,
                        "tokens": {},
                        "token_usage": {},
                        "latency_ms": round(latency, 2),
                    }
                )
                self._record_call(
                    None,
                    alias=alias,
                    node=node,
                    latency_ms=latency,
                    error=str(exc),
                )
                raise
            latency = (time.perf_counter() - t0) * 1000.0
            model = getattr(result, "model", None) or self.default_model
            usage = _usage_dict(result)
            content = ""
            if getattr(result, "message", None) is not None:
                content = result.message.content or ""
            span.output = {
                "success": True,
                "chars": len(content),
                "model": model,
            }
            span.metadata.update(
                {
                    "model": model,
                    "tokens": usage,
                    "token_usage": usage,
                    "latency_ms": round(latency, 2),
                }
            )
            self._record_call(
                result, alias=alias, node=node, latency_ms=latency
            )
            return result

    def _record_call(
        self,
        result: Any,
        *,
        alias: str,
        node: str,
        latency_ms: float | None,
        error: str | None = None,
    ) -> None:
        usage = _usage_dict(result)
        self.llm_calls.append(
            {
                "model": getattr(result, "model", None) or self.default_model,
                "model_alias": alias or self.model_alias,
                "node": node,
                "provider": self.provider,
                "latency_ms": round(latency_ms, 2) if latency_ms is not None else None,
                "token_usage": usage,
                "error": error,
            }
        )
