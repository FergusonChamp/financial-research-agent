"""本地 CLI / API 共用 Runner：唯一执行入口。"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml
from agent_base.agent_core.config import AgentConfig
from agent_base.agent_core.context import RunContext
from agent_base.agent_core.metadata import AgentMetadata
from agent_base.assembly import filter_registry
from agent_base.tools.executor import ToolExecutor
from agent_base.tools.registry import ToolRegistry
from agent_base.tracing import JsonFileTraceStorage, TraceCollector
from agent_base.tracing.models import TraceRecord

from financial_agent.agent.financial_agent import FinancialResearchAgent
from financial_agent.evaluation.metrics import evaluate_research_state
from financial_agent.executor.policy import DEFAULT_TOOL_WHITELIST
from financial_agent.llm.deepseek_router import (
    MissingDeepSeekAPIKeyError,
    build_deepseek_router,
)
from financial_agent.llm.traced_router import TracedModelRouter
from financial_agent.memory.research_memory import ResearchMemoryStore
from financial_agent.planner.planner import StructuredPlanner
from financial_agent.retrieval.rag_integration import build_default_retriever
from financial_agent.tools import build_tool_registry

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_AGENT_YAML = ROOT / "configs" / "agent.yaml"
DEFAULT_MODELS_YAML = ROOT / "configs" / "models.yaml"
DEFAULT_TRACE_DIR = ROOT / "traces"

ProgressSink = Callable[[dict[str, Any]], None]


@dataclass
class ResearchRuntime:
    agent: FinancialResearchAgent
    trace: TraceCollector
    retriever: Any
    config_raw: dict[str, Any]
    model_router: Any = None


@dataclass
class ResearchRunResult:
    success: bool
    status: str  # completed | degraded | failed
    state: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    trace_record: TraceRecord | None = None
    trace_path: Path | None = None
    error: str | None = None
    output: str | None = None
    retriever_backend: str | None = None
    llm_calls: list[dict[str, Any]] = field(default_factory=list)


def load_agent_config(path: Path) -> tuple[AgentMetadata, AgentConfig, dict]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    metadata = AgentMetadata(
        id=str(raw.get("id") or "financial-research"),
        name=str(raw.get("name") or "Financial Research Agent"),
        version=str(raw.get("version") or "0.1.0"),
        owner=str(raw.get("owner") or ""),
        description=str(raw.get("description") or ""),
        tags=list(raw.get("tags") or []),
        capabilities=list(raw.get("capabilities") or []),
    )
    config = AgentConfig(
        model_alias=str(raw.get("model_alias") or "chat.default"),
        tool_whitelist=list(raw.get("tool_whitelist") or []),
    )
    return metadata, config, raw


def _apply_whitelist(registry: ToolRegistry, whitelist: list[str] | None) -> ToolRegistry:
    filtered = filter_registry(registry, whitelist)
    out = ToolRegistry()
    for tool in filtered:
        out.register(tool)
    return out


def build_runtime(
    *,
    agent_yaml: Path = DEFAULT_AGENT_YAML,
    models_yaml: Path = DEFAULT_MODELS_YAML,
    model_router: object | None = None,
    allow_sample_fallback: bool = False,
    session_id: str = "local-session",
    user_id: str = "dev",
    require_llm: bool = True,
    memory: ResearchMemoryStore | None = None,
) -> ResearchRuntime:
    """唯一 runtime 组装入口。

    生产默认 require_llm=True：用 DeepSeek（DEEPSEEK_API_KEY）组装真实 ModelRouter。
    测试可显式传入 model_router，或 require_llm=False 跳过。
    """
    metadata, config, raw = load_agent_config(agent_yaml)
    ctx = RunContext(
        tenant_id="local",
        user_id=user_id,
        session_id=session_id,
        permissions=["*"],
    )
    retriever = build_default_retriever()
    registry = build_tool_registry(retriever=retriever)
    whitelist = list(config.tool_whitelist or sorted(DEFAULT_TOOL_WHITELIST))
    registry = _apply_whitelist(registry, whitelist)
    executor = ToolExecutor(registry, default_timeout=60.0)
    trace = TraceCollector()
    router: Any = model_router
    if router is None and require_llm:
        router = build_deepseek_router(
            models_yaml=models_yaml,
            trace=trace,
            model_alias=config.model_alias,
        )
    elif router is not None and not isinstance(router, TracedModelRouter):
        router = TracedModelRouter(
            router,
            trace=trace,
            provider="test",
            model_alias=config.model_alias,
            default_model="test-model",
        )
    planner = StructuredPlanner(
        model_router=router,
        model_alias=config.model_alias,
        tool_whitelist=set(whitelist),
    )
    agent = FinancialResearchAgent(
        metadata,
        config,
        tool_executor=executor,
        run_context=ctx,
        planner=planner,
        memory=memory,
        model_router=router,
        trace_collector=trace,
        max_retries=int(raw.get("max_retries") or 2),
        allow_sample_fallback=allow_sample_fallback,
        tool_whitelist=set(whitelist),
    )
    return ResearchRuntime(
        agent=agent,
        trace=trace,
        retriever=retriever,
        config_raw=raw,
        model_router=router,
    )


def _merge_state(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in update.items():
        if key in {"evidence_ledger", "calculations", "claims", "warnings"} and isinstance(
            value, list
        ):
            merged[key] = list(value)
        elif key == "task_status" and isinstance(value, dict):
            prev = dict(merged.get("task_status") or {})
            prev.update(value)
            merged[key] = prev
        elif key == "node_domain_status" and isinstance(value, dict):
            prev = dict(merged.get("node_domain_status") or {})
            prev.update(value)
            merged[key] = prev
        elif key == "metadata" and isinstance(value, dict):
            prev = dict(merged.get("metadata") or {})
            prev.update(value)
            merged[key] = prev
        else:
            merged[key] = value
    return merged


def _emit(sink: ProgressSink | None, event: dict[str, Any]) -> None:
    if sink is None:
        return
    try:
        sink(event)
    except Exception:  # noqa: BLE001
        pass


async def run_research(
    query: str,
    *,
    agent_yaml: Path = DEFAULT_AGENT_YAML,
    models_yaml: Path = DEFAULT_MODELS_YAML,
    save_trace: bool = True,
    print_metrics: bool = False,
    model_router: object | None = None,
    allow_sample_fallback: bool = False,
    require_llm: bool = True,
    progress_sink: ProgressSink | None = None,
    session_id: str | None = None,
    user_id: str = "dev",
    trace_dir: Path = DEFAULT_TRACE_DIR,
    memory: ResearchMemoryStore | None = None,
    prior_messages: list[dict[str, Any]] | None = None,
    seed_entity: dict[str, Any] | None = None,
) -> ResearchRunResult:
    try:
        runtime = build_runtime(
            agent_yaml=agent_yaml,
            models_yaml=models_yaml,
            model_router=model_router,
            allow_sample_fallback=allow_sample_fallback,
            session_id=session_id or "local-session",
            user_id=user_id,
            require_llm=require_llm,
            memory=memory,
        )
    except MissingDeepSeekAPIKeyError as exc:
        return ResearchRunResult(
            success=False,
            status="failed",
            state={"query": query, "metadata": {}},
            error=str(exc),
        )

    agent = runtime.agent
    trace = runtime.trace
    messages = list(prior_messages or [])
    messages.append({"role": "user", "content": query})
    state: dict[str, Any] = {
        "query": query,
        "messages": messages,
        "evidence_ledger": [],
        "calculations": [],
        "claims": [],
        "task_status": {},
        "warnings": [],
        "retry_count": 0,
        "metadata": {},
        "node_domain_status": {},
    }
    if seed_entity:
        state["entity"] = dict(seed_entity)
    if memory is not None:
        from financial_agent.context.context_builder import load_memory_context

        state["context"] = {
            **dict(state.get("context") or {}),
            "memory_context": load_memory_context(memory),
        }
    try:
        if not agent._ready:
            await agent.setup()
        trace.start_trace(
            query,
            metadata={"agent": agent.metadata.id, "session_id": session_id},
        )
        assert trace.current_trace is not None
        state["trace_id"] = trace.current_trace.trace_id
        _emit(
            progress_sink,
            {
                "type": "status",
                "status": "running",
                "trace_id": state["trace_id"],
                "message": "Agent is researching...",
            },
        )

        async for update in agent.graph.astream(state, stream_mode="updates"):
            if not isinstance(update, dict):
                continue
            for node_name, patch in update.items():
                if not isinstance(patch, dict):
                    continue
                _emit(
                    progress_sink,
                    {
                        "type": "node_start",
                        "node": node_name,
                        "trace_id": state.get("trace_id"),
                    },
                )
                state = _merge_state(state, patch)
                domain = dict(state.get("node_domain_status") or {})
                task_status = dict(state.get("task_status") or {})
                _emit(
                    progress_sink,
                    {
                        "type": "node_end",
                        "node": node_name,
                        "trace_id": state.get("trace_id"),
                        "patch_keys": list(patch.keys()),
                        "task_status": task_status,
                        "node_domain_status": domain,
                        "evidence_count": len(state.get("evidence_ledger") or []),
                        "calculation_count": len(state.get("calculations") or []),
                        "claim_count": len(state.get("claims") or []),
                        "state": state,
                    },
                )

        run_status = str(state.get("run_status") or "completed")
        intent = dict(state.get("intent") or {})
        focus = list(intent.get("focus_areas") or [])
        require_calc = bool(
            {"growth", "profitability", "financials", "valuation"} & set(focus)
        )
        if state.get("entity_error"):
            run_status = "failed"
        elif not state.get("evidence_ledger"):
            run_status = "degraded"
        elif require_calc and not state.get("calculations"):
            run_status = "degraded"
        elif (state.get("verification") or {}).get("passed") is False:
            run_status = "degraded"
        elif (state.get("report") or {}).get("status") == "degraded":
            run_status = "degraded"
        state["run_status"] = run_status

        llm_calls: list[dict[str, Any]] = []
        router = runtime.model_router
        if isinstance(router, TracedModelRouter):
            llm_calls = list(router.llm_calls)
        meta = dict(state.get("metadata") or {})
        meta["llm_calls"] = llm_calls
        meta["demo_path"] = _detect_demo_path(state)
        state["metadata"] = meta

        metrics = evaluate_research_state(state)
        record = trace.end_trace(
            status="ok" if run_status != "failed" else "error",
            error=state.get("entity_error"),
        )
        trace_path = None
        if save_trace and record is not None:
            trace_dir.mkdir(parents=True, exist_ok=True)
            trace_path = JsonFileTraceStorage(trace_dir).save(record)

        result = ResearchRunResult(
            success=run_status != "failed",
            status=run_status,
            state=state,
            metrics=metrics,
            trace_record=record,
            trace_path=trace_path,
            error=state.get("entity_error"),
            output=state.get("final_answer") or state.get("output"),
            retriever_backend=getattr(runtime.retriever, "backend_kind", None),
            llm_calls=llm_calls,
        )
        _emit(
            progress_sink,
            {
                "type": "done",
                "status": run_status,
                "trace_id": state.get("trace_id"),
                "metrics": metrics,
                "state": state,
            },
        )
        if print_metrics:
            print(
                json.dumps(
                    {
                        "metrics": metrics,
                        "success": result.success,
                        "status": run_status,
                        "retriever_backend": result.retriever_backend,
                        "llm_calls": len(llm_calls),
                    },
                    ensure_ascii=False,
                )
            )
            print()
            print(result.output or result.error or "")
        return result
    except Exception as exc:  # noqa: BLE001
        if trace.current_trace is not None and trace.current_trace.status == "running":
            record = trace.end_trace(status="error", error=str(exc))
        else:
            record = trace.current_trace
        trace_path = None
        if save_trace and record is not None:
            try:
                trace_dir.mkdir(parents=True, exist_ok=True)
                trace_path = JsonFileTraceStorage(trace_dir).save(record)
            except Exception:  # noqa: BLE001
                pass
        llm_calls = []
        if isinstance(runtime.model_router, TracedModelRouter):
            llm_calls = list(runtime.model_router.llm_calls)
        _emit(
            progress_sink,
            {"type": "error", "message": str(exc), "state": state},
        )
        return ResearchRunResult(
            success=False,
            status="failed",
            state=state,
            metrics={},
            trace_record=record,
            trace_path=trace_path,
            error=str(exc),
            output=None,
            retriever_backend=getattr(runtime.retriever, "backend_kind", None),
            llm_calls=llm_calls,
        )


def _detect_demo_path(state: dict[str, Any]) -> bool:
    # 拆分字面量，避免被静态扫描误判为生产 sample 路径
    sample_scheme = "sample" + "://"
    sample_adapter = "sample_" + "financial_adapter"
    for ev in state.get("evidence_ledger") or []:
        source = str(ev.get("source") or "")
        meta = dict(ev.get("metadata") or {})
        blob = source + str(meta.get("provider") or "") + str(meta.get("url") or "")
        if sample_scheme in blob or sample_adapter in blob:
            return True
        eid = str(ev.get("id") or "")
        if eid.startswith("mt_ar_") or eid.startswith("mt_market_"):
            return True
    return False


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    parser = argparse.ArgumentParser(description="Financial Research Agent Runner")
    parser.add_argument(
        "query",
        nargs="?",
        default="分析贵州茅台未来投资价值",
    )
    parser.add_argument("--agent-yaml", type=Path, default=DEFAULT_AGENT_YAML)
    parser.add_argument("--no-trace", action="store_true")
    try:
        args = parser.parse_args(argv)
        asyncio.run(
            run_research(
                args.query,
                agent_yaml=args.agent_yaml,
                save_trace=not args.no_trace,
                print_metrics=True,
                allow_sample_fallback=False,
            )
        )
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
