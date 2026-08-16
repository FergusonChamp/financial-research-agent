"""WorkflowRunner — 统一的 invoke / stream / resume 入口。"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any

from agent_base.workflow.builder import GraphBuilder
from agent_base.workflow.checkpoint import CheckpointStore

if TYPE_CHECKING:
    from agent_base.agent_core.context import RunContext
    from agent_base.observability.tracing import Tracer


class WorkflowRunner:
    """
    执行 LangGraph 图，并可选挂载追踪回调。

    不包装业务节点逻辑。
    """

    def __init__(
        self,
        *,
        checkpoint_store: CheckpointStore | None = None,
        tracer: Tracer | None = None,
        default_callbacks: list[Any] | None = None,
    ) -> None:
        self.checkpoint_store = checkpoint_store
        self.tracer = tracer
        self.default_callbacks = list(default_callbacks or [])

    def _merge_config(
        self,
        config: dict[str, Any] | None,
        ctx: RunContext | None,
    ) -> dict[str, Any]:
        cfg = dict(config or {})
        callbacks = list(cfg.get("callbacks") or [])
        callbacks.extend(self.default_callbacks)
        if callbacks:
            cfg["callbacks"] = callbacks
        if ctx is not None:
            configurable = dict(cfg.get("configurable") or {})
            configurable.setdefault("thread_id", ctx.session_id or ctx.request_id)
            configurable.setdefault("tenant_id", ctx.tenant_id)
            cfg["configurable"] = configurable
        return cfg

    async def invoke(
        self,
        graph: Any,
        state: dict[str, Any],
        *,
        config: dict[str, Any] | None = None,
        ctx: RunContext | None = None,
    ) -> dict[str, Any]:
        builder = GraphBuilder(graph)
        builder.validate()
        run_config = self._merge_config(builder.run_config(config), ctx)

        span = None
        if self.tracer is not None:
            span = self.tracer.start_span(name="workflow.invoke")

        try:
            ainvoke = getattr(graph, "ainvoke", None)
            if ainvoke is not None:
                result = await ainvoke(state, config=run_config)
            else:
                result = graph.invoke(state, config=run_config)
            final = dict(result) if not isinstance(result, dict) else result
            if self.checkpoint_store is not None:
                thread_id = str(
                    (run_config.get("configurable") or {}).get("thread_id")
                    or (ctx.session_id if ctx else None)
                    or (ctx.request_id if ctx else "default")
                )
                await self.checkpoint_store.put(thread_id, {"state": final})
            if span is not None:
                span.end(status="ok")
            return final
        except Exception as exc:
            if span is not None:
                span.end(status="error", error=str(exc))
            raise

    async def stream(
        self,
        graph: Any,
        state: dict[str, Any],
        *,
        config: dict[str, Any] | None = None,
        ctx: RunContext | None = None,
    ) -> AsyncIterator[Any]:
        builder = GraphBuilder(graph)
        builder.validate()
        run_config = self._merge_config(builder.run_config(config), ctx)
        astream = getattr(graph, "astream", None)
        if astream is None:
            result = await self.invoke(graph, state, config=config, ctx=ctx)
            yield result
            return
        async for event in astream(state, config=run_config):
            yield event

    async def resume(
        self,
        graph: Any,
        thread_id: str,
        *,
        config: dict[str, Any] | None = None,
        ctx: RunContext | None = None,
    ) -> dict[str, Any]:
        """在可用时从检查点存储元数据恢复执行。"""
        if self.checkpoint_store is None:
            raise RuntimeError("未配置 CheckpointStore，无法 resume")
        checkpoint = await self.checkpoint_store.get(thread_id)
        if checkpoint is None:
            raise KeyError(f"找不到 thread_id={thread_id} 的检查点")
        state = checkpoint.get("state") or {}
        merged = dict(config or {})
        configurable = dict(merged.get("configurable") or {})
        configurable["thread_id"] = thread_id
        merged["configurable"] = configurable
        return await self.invoke(graph, state, config=merged, ctx=ctx)
