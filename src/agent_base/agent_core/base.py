"""BaseAgent — 轻量生命周期封装；业务图由子类实现。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from agent_base.agent_core.config import AgentConfig
from agent_base.agent_core.context import RunContext
from agent_base.agent_core.metadata import AgentMetadata

if TYPE_CHECKING:
    from agent_base.llm.router import ModelRouter
    from agent_base.observability.tracing import Tracer
    from agent_base.tools.registry import ToolRegistry
    from agent_base.workflow.runner import WorkflowRunner


@dataclass
class RunResult:
    """Agent 单次运行的规范化结果。"""

    success: bool
    output: Any = None
    state: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    trace_id: str | None = None


class BaseAgent(ABC):
    """
    抽象 Agent：子类实现 `build_graph()`。

    不依赖检索 / 记忆 / 存储 — 可通过构造函数按需注入。
    """

    def __init__(
        self,
        metadata: AgentMetadata,
        config: AgentConfig | None = None,
        *,
        model_router: ModelRouter | None = None,
        tool_registry: ToolRegistry | None = None,
        workflow_runner: WorkflowRunner | None = None,
        tracer: Tracer | None = None,
    ) -> None:
        self.metadata = metadata
        self.config = config or AgentConfig()
        self.model_router = model_router
        self.tool_registry = tool_registry
        self.workflow_runner = workflow_runner
        self.tracer = tracer
        self._graph: Any = None
        self._ready = False

    @abstractmethod
    def build_graph(self) -> Any:
        """返回已编译的 LangGraph（或兼容）图对象。"""

    async def setup(self) -> None:
        """构建图并将 Agent 标记为就绪。"""
        self._graph = self.build_graph()
        self._ready = True

    async def shutdown(self) -> None:
        """释放 Agent 资源。"""
        self._graph = None
        self._ready = False

    @property
    def graph(self) -> Any:
        if not self._ready or self._graph is None:
            msg = f"Agent '{self.metadata.id}' 尚未初始化，请先 await setup()"
            raise RuntimeError(msg)
        return self._graph

    async def run(
        self,
        ctx: RunContext,
        input_state: dict[str, Any],
        *,
        config: dict[str, Any] | None = None,
    ) -> RunResult:
        """通过 WorkflowRunner 执行一次 invoke（或回退到 graph.ainvoke）。"""
        if not self._ready:
            await self.setup()

        trace_id = ctx.trace_id
        span = None
        if self.tracer is not None:
            span = self.tracer.start_span(
                name=f"agent.{self.metadata.id}.run",
                attributes={
                    "agent.id": self.metadata.id,
                    "tenant_id": ctx.tenant_id,
                    "user_id": ctx.user_id,
                    "request_id": ctx.request_id,
                },
            )
            if span.trace_id and not trace_id:
                trace_id = span.trace_id
                ctx.trace_id = trace_id

        try:
            if self.workflow_runner is not None:
                final_state = await self.workflow_runner.invoke(
                    self.graph,
                    input_state,
                    config=config,
                    ctx=ctx,
                )
            else:
                ainvoke = getattr(self.graph, "ainvoke", None)
                if ainvoke is None:
                    raise RuntimeError("图未提供 ainvoke，且未配置 WorkflowRunner")
                final_state = await ainvoke(input_state, config=config or {})

            if span is not None:
                span.end(status="ok")
            return RunResult(
                success=True,
                output=final_state,
                state=dict(final_state),
                trace_id=trace_id,
            )
        except Exception as exc:  # noqa: BLE001 — 规范化为 RunResult
            if span is not None:
                span.end(status="error", error=str(exc))
            return RunResult(success=False, error=str(exc), trace_id=trace_id)

    async def stream(
        self,
        ctx: RunContext,
        input_state: dict[str, Any],
        *,
        config: dict[str, Any] | None = None,
    ):
        """在 WorkflowRunner 支持时流式输出图事件。"""
        if not self._ready:
            await self.setup()
        if self.workflow_runner is None:
            raise RuntimeError("流式执行需要配置 WorkflowRunner")
        async for event in self.workflow_runner.stream(
            self.graph,
            input_state,
            config=config,
            ctx=ctx,
        ):
            yield event
