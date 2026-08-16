"""构建 compile 的金融研究 Plan-Execute LangGraph。"""

from __future__ import annotations

from typing import Any

try:
    from langgraph.graph import END, START, StateGraph
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "缺少依赖 langgraph。请安装: pip install -e \".[dev]\" "
        "并确保 agent-base[workflow] 可用"
    ) from exc

from agent_base.agent_core.context import RunContext
from agent_base.tools.executor import ToolExecutor
from agent_base.tracing import TraceCollector

from financial_agent.agent.nodes import (
    FinancialNodeFactory,
    route_after_gate,
    route_after_merge,
    route_after_resolve,
    route_after_select,
)
from financial_agent.agent.state import FinancialAgentState
from financial_agent.analysis import (
    AnalysisExecutor,
    FinancialExecutor,
    ResearchExecutor,
    ValuationExecutor,
)
from financial_agent.context.engine import (
    ContextBuilderEngine,
    create_default_context_engine,
)
from financial_agent.executor.engine import BoundedExecutionEngine
from financial_agent.executor.policy import DEFAULT_TOOL_WHITELIST
from financial_agent.memory.research_memory import ResearchMemoryStore
from financial_agent.planner.planner import StructuredPlanner


def build_financial_graph(
    *,
    tool_executor: ToolExecutor,
    run_context: RunContext,
    planner: StructuredPlanner | None = None,
    memory: ResearchMemoryStore | None = None,
    trace_collector: TraceCollector | None = None,
    max_retries: int = 2,
    allow_sample_fallback: bool = False,
    tool_whitelist: set[str] | None = None,
    available_tools: list[str] | None = None,
    context_engine: ContextBuilderEngine | None = None,
    context_assembler: ContextBuilderEngine | None = None,
    model_router: Any | None = None,
    model_alias: str = "chat.default",
) -> Any:
    """组装 Plan-Execute 图。"""
    context_builder = (
        context_engine or context_assembler or create_default_context_engine()
    )
    whitelist = set(tool_whitelist or DEFAULT_TOOL_WHITELIST)
    planner = planner or StructuredPlanner(
        model_router=model_router,
        model_alias=model_alias,
        tool_whitelist=whitelist,
        context_engine=context_builder,
    )
    if hasattr(planner, "context_engine"):
        planner.context_engine = context_builder
    memory = memory or ResearchMemoryStore()
    engine = BoundedExecutionEngine(
        research=ResearchExecutor(tool_executor, trace_collector=trace_collector),
        financial=FinancialExecutor(
            tool_executor,
            allow_sample_fallback=allow_sample_fallback,
            trace_collector=trace_collector,
        ),
        valuation=ValuationExecutor(
            tool_executor,
            allow_sample_fallback=allow_sample_fallback,
            trace_collector=trace_collector,
        ),
        analysis=AnalysisExecutor(),
        tool_whitelist=whitelist,
    )
    tools = available_tools or sorted(whitelist)
    factory = FinancialNodeFactory(
        planner=planner,
        engine=engine,
        memory=memory,
        run_context=run_context,
        tool_executor=tool_executor,
        context_engine=context_builder,
        trace_collector=trace_collector,
        max_retries=max_retries,
        available_tools=tools,
        model_router=model_router,
        model_alias=model_alias,
    )
    nodes = factory.build()

    graph = StateGraph(FinancialAgentState)
    for name, fn in nodes.items():
        graph.add_node(name, fn)

    graph.add_edge(START, "resolve_intent_entity")
    graph.add_conditional_edges(
        "resolve_intent_entity",
        route_after_resolve,
        {
            "select_ready_tasks": "select_ready_tasks",
            "finalize_direct_answer": "finalize_direct_answer",
        },
    )
    graph.add_edge("finalize_direct_answer", "save_memory")
    graph.add_conditional_edges(
        "select_ready_tasks",
        route_after_select,
        {
            "execute_task": "execute_task",
            "annotate_evidence": "annotate_evidence",
        },
    )
    graph.add_edge("execute_task", "merge_task_result")
    graph.add_conditional_edges(
        "merge_task_result",
        route_after_merge,
        {
            "select_ready_tasks": "select_ready_tasks",
            "annotate_evidence": "annotate_evidence",
        },
    )
    graph.add_edge("annotate_evidence", "emit_analysis_signals")
    graph.add_edge("emit_analysis_signals", "infer_research_drivers")
    graph.add_edge("infer_research_drivers", "compose_research_thesis")
    graph.add_edge("compose_research_thesis", "generate_report")
    graph.add_edge("generate_report", "verify_report")
    graph.add_edge("verify_report", "quality_gate")
    graph.add_conditional_edges(
        "quality_gate",
        route_after_gate,
        {
            "select_ready_tasks": "select_ready_tasks",
            "resolve_intent_entity": "resolve_intent_entity",
            "save_memory": "save_memory",
        },
    )
    graph.add_edge("save_memory", END)
    return graph.compile()
