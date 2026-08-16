"""FinancialResearchAgent：继承 BaseAgent。"""

from __future__ import annotations

from typing import Any

from agent_base.agent_core.base import BaseAgent, RunResult
from agent_base.agent_core.config import AgentConfig
from agent_base.agent_core.context import RunContext
from agent_base.agent_core.metadata import AgentMetadata
from agent_base.tools.executor import ToolExecutor
from agent_base.tracing import TraceCollector

from financial_agent.agent.graph import build_financial_graph
from financial_agent.context.engine import (
    ContextBuilderEngine,
    create_default_context_engine,
)
from financial_agent.executor.policy import DEFAULT_TOOL_WHITELIST
from financial_agent.memory.research_memory import ResearchMemoryStore
from financial_agent.planner.planner import StructuredPlanner


class FinancialResearchAgent(BaseAgent):
    """单公司金融研究 Plan-Execute Agent。"""

    def __init__(
        self,
        metadata: AgentMetadata,
        config: AgentConfig | None = None,
        *,
        tool_executor: ToolExecutor,
        run_context: RunContext,
        planner: StructuredPlanner | None = None,
        memory: ResearchMemoryStore | None = None,
        trace_collector: TraceCollector | None = None,
        max_retries: int = 2,
        allow_sample_fallback: bool = False,
        tool_whitelist: set[str] | None = None,
        context_engine: ContextBuilderEngine | None = None,
        context_assembler: ContextBuilderEngine | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(metadata, config, **kwargs)
        self.tool_executor = tool_executor
        self.run_context = run_context
        self.context_engine = (
            context_engine or context_assembler or create_default_context_engine()
        )
        self.tool_whitelist = set(tool_whitelist or DEFAULT_TOOL_WHITELIST)
        self.planner = planner or StructuredPlanner(
            model_router=kwargs.get("model_router") or getattr(self, "model_router", None),
            tool_whitelist=self.tool_whitelist,
            context_engine=self.context_engine,
        )
        # 若构造时传入 model_router（BaseAgent 也接收），同步到 planner
        if self.model_router is not None and self.planner.model_router is None:
            self.planner.model_router = self.model_router
        self.memory = memory or ResearchMemoryStore()
        self.trace_collector = trace_collector
        self.max_retries = max_retries
        self.allow_sample_fallback = allow_sample_fallback

    def build_graph(self) -> Any:
        return build_financial_graph(
            tool_executor=self.tool_executor,
            run_context=self.run_context,
            planner=self.planner,
            memory=self.memory,
            trace_collector=self.trace_collector,
            max_retries=self.max_retries,
            allow_sample_fallback=self.allow_sample_fallback,
            tool_whitelist=self.tool_whitelist,
            available_tools=sorted(self.tool_whitelist),
            context_engine=self.context_engine,
            model_router=getattr(self, "model_router", None),
            model_alias=str(
                getattr(self.config, "model_alias", None) or "chat.default"
            ),
        )

    async def research(self, query: str) -> RunResult:
        if self.trace_collector is not None:
            self.trace_collector.start_trace(
                query, metadata={"agent": self.metadata.id}
            )
        try:
            if not self._ready:
                await self.setup()
            initial: dict[str, Any] = {
                "query": query,
                "messages": [{"role": "user", "content": query}],
                "evidence_ledger": [],
                "calculations": [],
                "claims": [],
                "task_status": {},
                "warnings": [],
                "retry_count": 0,
                "metadata": {},
                "analysis_signals": [],
                "scenarios": [],
                "signal_limitations": [],
                "evidence_annotations": [],
                "research_drivers": [],
                "research_thesis": None,
                "counter_check": None,
            }
            if (
                self.trace_collector is not None
                and self.trace_collector.current_trace is not None
            ):
                initial["trace_id"] = self.trace_collector.current_trace.trace_id
            final_state = await self.graph.ainvoke(initial)
            if self.trace_collector is not None:
                self.trace_collector.end_trace(status="ok")
            return RunResult(
                success=True,
                output=final_state.get("final_answer") or final_state.get("output"),
                state=dict(final_state),
                trace_id=initial.get("trace_id") or final_state.get("trace_id"),
            )
        except Exception as exc:  # noqa: BLE001
            if self.trace_collector is not None:
                self.trace_collector.end_trace(status="error", error=str(exc))
            return RunResult(success=False, error=str(exc), output=None, state={})
