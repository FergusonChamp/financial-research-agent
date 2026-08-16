"""LangGraph 节点工厂。"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from agent_base.agent_core.context import RunContext
from agent_base.tools.executor import ToolExecutor
from agent_base.tracing import TraceCollector

from financial_agent.agent.llm_report import generate_llm_report
from financial_agent.agent.report import generate_report, render_final_answer
from financial_agent.agent.report_grounding import ground_report_body
from financial_agent.agent.state import FinancialAgentState
from financial_agent.context.engine import (
    ContextBudgetError,
    ContextBuilderEngine,
    ContextSource,
    create_default_context_engine,
)
from financial_agent.context.node_policies import (
    QUALITY_GATE_CONTEXT_POLICY,
    REPORT_CONTEXT_POLICY,
)
from financial_agent.evidence.ledger import EvidenceLedger
from financial_agent.evidence.schemas import (
    CalculationResult,
    Claim,
    DateRange,
    EntityRef,
    Evidence,
    MemorySummary,
    ResearchPlan,
    TaskResult,
    TaskStatus,
    VerificationResult,
)
from financial_agent.executor.engine import BoundedExecutionEngine
from financial_agent.llm.traced_router import reset_llm_node, set_llm_node
from financial_agent.memory.research_memory import ResearchMemoryStore
from financial_agent.planner.intent import build_search_query
from financial_agent.planner.planner import StructuredPlanner
from financial_agent.prompts import (
    INTENT_PLANNER_PROMPT,
    PLANNER_PROMPT,
    QUALITY_GATE_PROMPT,
    REPORT_PROMPT,
)
from financial_agent.verification.answerability import (
    assess_answerability,
    assess_answerability_with_llm,
)
from financial_agent.verification.citation import verify_claims
from financial_agent.verification.evidence_completeness import (
    audit_evidence_completeness,
)
from financial_agent.verification.quality_gate import decide_quality_gate


_TRACE_IO: dict[str, dict[str, list[str]]] = {
    "resolve_intent_entity": {
        "input": ["query", "replan_advice", "unanswered_aspects"],
        "output": [
            "context",
            "intent_context",
            "entity",
            "intent_solution",
            "plan",
            "needs_research",
        ],
    },
    "finalize_direct_answer": {
        "input": ["intent_solution", "query"],
        "output": ["final_answer", "report"],
    },
    "select_ready_tasks": {
        "input": ["plan", "task_status"],
        "output": ["current_task_id"],
    },
    "execute_task": {
        "input": ["task_context", "available_tools", "retrieval_context"],
        "output": ["last_task_result"],
    },
    "merge_task_result": {
        "input": ["last_task_result"],
        "output": ["evidence_ledger", "calculations", "claims", "task_status"],
    },
    "annotate_evidence": {
        "input": ["evidence_ledger"],
        "output": ["evidence_ledger", "evidence_annotations"],
    },
    "emit_analysis_signals": {
        "input": [
            "facts",
            "calculations",
            "evidence_ledger",
            "evidence_annotations",
            "intent",
        ],
        "output": ["analysis_signals", "scenarios", "claims", "signal_limitations"],
    },
    "infer_research_drivers": {
        "input": [
            "analysis_signals",
            "evidence_annotations",
            "signal_limitations",
            "evidence_ledger",
        ],
        "output": ["research_drivers"],
    },
    "compose_research_thesis": {
        "input": [
            "analysis_signals",
            "evidence_annotations",
            "research_drivers",
            "facts",
            "intent",
            "scenarios",
            "signal_limitations",
        ],
        "output": ["research_thesis", "counter_check", "scenarios"],
    },
    "generate_report": {
        "input": [
            "plan",
            "evidence_ledger",
            "calculations",
            "claims",
            "analysis_signals",
            "research_drivers",
            "scenarios",
            "research_thesis",
            "counter_check",
        ],
        "output": ["report"],
    },
    "verify_report": {
        "input": ["report", "claims", "evidence_ledger", "calculations"],
        "output": ["verification"],
    },
    "quality_gate": {
        "input": [
            "query",
            "verification",
            "report",
            "evidence_ledger",
            "calculations",
            "intent",
        ],
        "output": [
            "gate_action",
            "run_status",
            "final_answer",
            "unanswered_aspects",
            "replan_advice",
        ],
    },
    "save_memory": {
        "input": ["entity", "plan", "context"],
        "output": ["context"],
    },
}


def _wrap(
    name: str,
    fn: Callable[[FinancialAgentState], Any],
    trace: TraceCollector | None,
) -> Callable[[FinancialAgentState], Any]:
    if trace is None:
        return fn

    async def wrapped(state: FinancialAgentState) -> dict[str, Any]:
        with trace.span(name, input={"query": state.get("query")}) as span:
            out = await fn(state)
            meta = out.get("metadata") if isinstance(out.get("metadata"), dict) else {}
            span.output = {
                k: out.get(k)
                for k in (
                    "plan",
                    "current_task_id",
                    "gate_action",
                    "final_answer",
                    "verification",
                    "context",
                )
                if k in out
            }
            if "plan" in out:
                span.output["research_plan"] = out.get("plan")
            # Phase1：统一记录 context keys / llm_called
            io = _TRACE_IO.get(name) or {}
            span.output["node"] = name
            span.output["input_context_keys"] = list(io.get("input") or [])
            span.output["output_keys"] = list(io.get("output") or [])
            llm_called = bool(meta.get("llm_called"))
            if meta.get("report_generator") == "llm":
                llm_called = True
            span.output["llm_called"] = llm_called
            # domain 结果摘要（不记录 Chain of Thought）
            domain_summary: dict[str, Any] = {}
            if "task_status" in out:
                domain_summary["task_status"] = out.get("task_status")
            if out.get("current_task_id"):
                domain_summary["task_id"] = out.get("current_task_id")
            if "evidence_ledger" in out:
                domain_summary["evidence_count"] = len(out.get("evidence_ledger") or [])
            if "calculations" in out:
                domain_summary["calculation_count"] = len(out.get("calculations") or [])
            if "claims" in out:
                domain_summary["claim_count"] = len(out.get("claims") or [])
            if "analysis_signals" in out:
                domain_summary["analysis_signal_count"] = len(
                    out.get("analysis_signals") or []
                )
            elif meta.get("analysis_signal_count") is not None:
                domain_summary["analysis_signal_count"] = meta.get(
                    "analysis_signal_count"
                )
            if "research_drivers" in out:
                domain_summary["research_driver_count"] = len(
                    out.get("research_drivers") or []
                )
            elif meta.get("research_driver_count") is not None:
                domain_summary["research_driver_count"] = meta.get(
                    "research_driver_count"
                )
            if "research_thesis" in out:
                domain_summary["has_research_thesis"] = out.get("research_thesis") is not None
            elif "has_research_thesis" in meta:
                domain_summary["has_research_thesis"] = bool(
                    meta.get("has_research_thesis")
                )
            report = out.get("report")
            if isinstance(report, dict):
                domain_summary["report_status"] = report.get("status")
            verification = out.get("verification")
            if isinstance(verification, dict):
                domain_summary["passed"] = verification.get("passed")
            if "gate_action" in out:
                domain_summary["gate_action"] = out.get("gate_action")
            if "node_domain_status" in out:
                domain_summary["node_domain_status"] = out.get("node_domain_status")
            if "run_status" in out:
                domain_summary["run_status"] = out.get("run_status")
            if domain_summary:
                span.output["domain"] = domain_summary
            # context 摘要
            for key, val in meta.items():
                if not str(key).startswith("context_"):
                    continue
                if isinstance(val, dict):
                    span.output[key] = {
                        "items": [
                            {"id": item.get("id"), "type": item.get("type")}
                            for item in (val.get("items") or [])
                            if isinstance(item, dict)
                        ],
                        "budget_chars": val.get("budget_chars"),
                        "char_count": val.get("char_count"),
                        "prompt_version": val.get("prompt_version"),
                    }
                elif isinstance(val, list):
                    span.output[key] = [
                        {"id": item.get("id"), "type": item.get("type")}
                        for item in val
                        if isinstance(item, dict)
                    ]
            return out

    return wrapped

class FinancialNodeFactory:
    def __init__(
        self,
        *,
        planner: StructuredPlanner,
        engine: BoundedExecutionEngine,
        memory: ResearchMemoryStore,
        run_context: RunContext,
        tool_executor: ToolExecutor,
        context_engine: ContextBuilderEngine | None = None,
        context_assembler: ContextBuilderEngine | None = None,
        trace_collector: TraceCollector | None = None,
        max_retries: int = 2,
        available_tools: list[str] | None = None,
        model_router: Any | None = None,
        model_alias: str = "chat.default",
    ) -> None:
        self.planner = planner
        self.engine = engine
        self.memory = memory
        self.ctx = run_context
        self.tool_executor = tool_executor
        self.context_engine = (
            context_engine or context_assembler or create_default_context_engine()
        )
        self.trace = trace_collector
        self.max_retries = max_retries
        self.available_tools = list(available_tools or [])
        self.model_router = model_router
        self.model_alias = model_alias

    def build(self) -> dict[str, Callable]:
        return {
            "resolve_intent_entity": _wrap(
                "resolve_intent_entity", self.resolve_intent_entity, self.trace
            ),
            "finalize_direct_answer": _wrap(
                "finalize_direct_answer", self.finalize_direct_answer, self.trace
            ),
            "select_ready_tasks": _wrap(
                "select_ready_tasks", self.select_ready_tasks, self.trace
            ),
            "execute_task": _wrap("execute_task", self.execute_task, self.trace),
            "merge_task_result": _wrap(
                "merge_task_result", self.merge_task_result, self.trace
            ),
            "annotate_evidence": _wrap(
                "annotate_evidence", self.annotate_evidence, self.trace
            ),
            "emit_analysis_signals": _wrap(
                "emit_analysis_signals", self.emit_analysis_signals, self.trace
            ),
            "infer_research_drivers": _wrap(
                "infer_research_drivers", self.infer_research_drivers, self.trace
            ),
            "compose_research_thesis": _wrap(
                "compose_research_thesis", self.compose_research_thesis, self.trace
            ),
            "generate_report": _wrap(
                "generate_report", self.generate_report_node, self.trace
            ),
            "verify_report": _wrap("verify_report", self.verify_report, self.trace),
            "quality_gate": _wrap("quality_gate", self.quality_gate, self.trace),
            "save_memory": _wrap("save_memory", self.save_memory, self.trace),
        }

    def _empty_ledgers(self) -> dict[str, Any]:
        return {
            "task_status": {},
            "evidence_ledger": [],
            "calculations": [],
            "claims": [],
        }

    def _intent_context_payload(
        self,
        *,
        query: str,
        entity: dict[str, Any] | EntityRef,
        compare_entities: list[dict[str, Any]] | None = None,
        period: dict[str, Any] | DateRange | None = None,
        intent_solution: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        from financial_agent.context.context_builder import (
            build_intent_context,
            sync_mirrors_from_intent_context,
        )

        if isinstance(entity, EntityRef):
            ent = entity
        else:
            ent = EntityRef.model_validate(
                {
                    "name": (entity or {}).get("name") or "",
                    "ticker": (entity or {}).get("ticker"),
                    "industry": (entity or {}).get("industry"),
                    "aliases": list((entity or {}).get("aliases") or []),
                    "market": (entity or {}).get("market") or "A-share",
                }
            )
        peers = [
            EntityRef.model_validate(p) if not isinstance(p, EntityRef) else p
            for p in (compare_entities or [])
        ]
        per = (
            period
            if isinstance(period, DateRange)
            else DateRange.model_validate(period or {})
        )
        entities = [ent] if ent.name or ent.ticker else []
        solution = dict(intent_solution or {})
        # intent.type 用历史枚举；framework 用公司投资等模板名
        intent_qtype = str(solution.get("question_type") or "")
        framework_qtype = intent_qtype or None
        if intent_qtype == "company_investment_analysis":
            intent_qtype = "investment_analysis"
        ic = build_intent_context(
            query=query,
            entities=entities,
            compare_entities=peers,
            analysis_period=per,
            focus_areas=list(solution.get("focus_areas") or []) or None,
            question_type=intent_qtype or None,
            goal=str(solution.get("goal") or "") or None,
            framework_question_type=framework_qtype,
        )
        if solution.get("horizon"):
            ic.analysis_period.horizon = str(solution["horizon"])
        mirrors = sync_mirrors_from_intent_context(ic)
        return {
            "intent_context": ic.model_dump(),
            **mirrors,
        }

    async def _resolve_entity_fields(
        self, state: FinancialAgentState
    ) -> dict[str, Any]:
        """仅解析实体/期间；replan 且已有实体时复用。"""
        from financial_agent.planner.entity_resolve import (
            looks_like_pronoun_followup,
            normalize_entity_dict,
            seed_entity_usable,
        )
        from financial_agent.tools.company_resolver import CompanyResolverTool

        query = str(state.get("query") or "")
        warnings = list(state.get("warnings") or [])
        node_status = dict(state.get("node_domain_status") or {})
        seed = dict(state.get("entity") or {})
        replan_count = int(state.get("replan_count") or 0)

        if replan_count > 0 and seed_entity_usable(seed):
            period = dict(state.get("analysis_period") or {})
            if not period.get("label") and not period.get("start"):
                period = CompanyResolverTool()._resolve_period(query)
            node_status["resolve_entity"] = "done"
            return {
                "entity": normalize_entity_dict(seed),
                "period": period,
                "compare_entities": list(state.get("compare_entities") or []),
                "entity_error": None,
                "run_status": None,
                "warnings": warnings,
                "node_domain_status": node_status,
                "keep_ledgers": True,
            }

        if looks_like_pronoun_followup(query) and seed_entity_usable(seed):
            entity = normalize_entity_dict(seed)
            period = CompanyResolverTool()._resolve_period(query)
            self.memory.infer_preferences_from_query(query)
            warnings.append("entity_from_session_seed")
            node_status["resolve_entity"] = "done"
            return {
                "entity": entity,
                "period": period,
                "compare_entities": list(state.get("compare_entities") or []),
                "entity_error": None,
                "run_status": None,
                "warnings": warnings,
                "node_domain_status": node_status,
                "keep_ledgers": True,
            }

        if self.trace is not None:
            with self.trace.span(
                "tool:company_resolver",
                input={"tool": "company_resolver", "query": query},
            ) as span:
                resolved = await self.tool_executor.execute(
                    "company_resolver", {"query": query}, self.ctx
                )
                span.output = {
                    "success": resolved.success,
                    "entity": (resolved.output or {}).get("entity"),
                    "error": resolved.error,
                }
        else:
            resolved = await self.tool_executor.execute(
                "company_resolver", {"query": query}, self.ctx
            )

        if not resolved.success or not resolved.output:
            if seed_entity_usable(seed):
                entity = normalize_entity_dict(seed)
                period = CompanyResolverTool()._resolve_period(query)
                self.memory.infer_preferences_from_query(query)
                warnings.append(
                    f"entity_resolve_fallback_seed:{(resolved.error or 'entity_not_found')}"
                )
                node_status["resolve_entity"] = "done"
                return {
                    "entity": entity,
                    "period": period,
                    "compare_entities": [],
                    "entity_error": None,
                    "run_status": None,
                    "warnings": warnings,
                    "node_domain_status": node_status,
                    "keep_ledgers": True,
                }
            err = resolved.error or "entity_not_found"
            warnings.append(f"entity_not_found:{err}")
            node_status["resolve_entity"] = "failed"
            return {
                "entity": {"name": None, "ticker": None},
                "period": {"start": None, "end": None, "label": None},
                "compare_entities": [],
                "entity_error": err,
                "run_status": "failed",
                "warnings": warnings,
                "node_domain_status": node_status,
                "keep_ledgers": False,
            }

        entity = EntityRef.model_validate(resolved.output.get("entity") or {})
        period = DateRange.model_validate(resolved.output.get("period") or {})
        raw_entities = list(resolved.output.get("entities") or [])
        compare_entities: list[dict[str, Any]] = []
        for item in raw_entities:
            try:
                ref = EntityRef.model_validate(item)
            except Exception:  # noqa: BLE001
                continue
            if ref.ticker and ref.ticker != entity.ticker:
                compare_entities.append(ref.model_dump())
        if not entity.ticker:
            if seed_entity_usable(seed):
                entity_dict = normalize_entity_dict(seed)
                warnings.append("entity_missing_ticker_fallback_seed")
                node_status["resolve_entity"] = "done"
                return {
                    "entity": entity_dict,
                    "period": period.model_dump(),
                    "compare_entities": compare_entities,
                    "entity_error": None,
                    "run_status": None,
                    "warnings": warnings,
                    "node_domain_status": node_status,
                    "keep_ledgers": True,
                }
            warnings.append("entity_not_found:missing_ticker")
            node_status["resolve_entity"] = "failed"
            return {
                "entity": entity.model_dump(),
                "period": period.model_dump(),
                "compare_entities": compare_entities,
                "entity_error": "missing_ticker",
                "run_status": "failed",
                "warnings": warnings,
                "node_domain_status": node_status,
                "keep_ledgers": False,
            }

        self.memory.infer_preferences_from_query(query)
        node_status["resolve_entity"] = "done"
        return {
            "entity": entity.model_dump(),
            "period": period.model_dump(),
            "compare_entities": compare_entities,
            "entity_error": None,
            "run_status": None,
            "warnings": warnings,
            "node_domain_status": node_status,
            "keep_ledgers": True,
        }

    async def _materialize_research_plan(
        self, state: FinancialAgentState
    ) -> dict[str, Any]:
        """确定性编译 / gap / 可选 goal 润色；原 create_plan 核心逻辑。"""
        from financial_agent.context.context_builder import enrich_agent_context

        query = str(state.get("query") or "")
        node_status = dict(state.get("node_domain_status") or {})
        if state.get("entity_error") or state.get("run_status") == "failed":
            node_status["planning"] = "skipped"
            return {
                "plan": {
                    "entity": (state.get("entity") or {}).get("name") or "",
                    "ticker": (state.get("entity") or {}).get("ticker"),
                    "period": None,
                    "tasks": [],
                    "execution_order": [],
                },
                "task_status": {},
                "current_task_id": None,
                "node_domain_status": node_status,
                "metadata": {"llm_called": False},
                "needs_research": False,
            }

        entity_dict = dict(state.get("entity") or {})
        mem_summary = self.memory.load_summary()
        if (
            not state.get("entity_error")
            and not entity_dict.get("name")
            and mem_summary.current_entity
        ):
            entity_dict["name"] = mem_summary.current_entity

        entity = EntityRef.model_validate(entity_dict or {"name": "", "ticker": None})
        period = DateRange.model_validate(state.get("analysis_period") or {})
        memory = MemorySummary.model_validate(mem_summary.model_dump())
        peers = [
            EntityRef.model_validate(p)
            for p in (state.get("compare_entities") or [])
            if isinstance(p, dict) or hasattr(p, "model_dump")
        ]

        unanswered = list(state.get("unanswered_aspects") or [])
        replan_count = int(state.get("replan_count") or 0)
        agent_ctx = enrich_agent_context(
            intent_context=(state.get("context") or {}).get("intent_context"),
            memory_store=self.memory,
            tool_whitelist=self.available_tools,
            execution_context={
                "replan_count": replan_count,
                "unanswered_aspects": unanswered,
                "prior_task_status": dict(state.get("task_status") or {}),
                "replan_advice": dict(state.get("replan_advice") or {}),
            },
            existing=dict(state.get("context") or {}),
        )
        state_for_plan = dict(state)
        state_for_plan["entity"] = entity.model_dump()
        state_for_plan["context"] = agent_ctx.model_dump()
        state_for_plan["requirement"] = dict(state.get("requirement") or {})
        state_for_plan["memory_summary"] = agent_ctx.memory_context

        from financial_agent.research.requirements import requirements_to_summary

        framework_raw = dict(state.get("research_framework") or {})
        schema_raw = dict(state.get("requirement_schema") or {})
        cap_raw = dict(state.get("capability_plan") or {})
        proc_raw = dict(state.get("research_procedure") or {})
        intent_solution = dict(state.get("intent_solution") or {})

        warnings = list(state.get("warnings") or [])
        token = set_llm_node("resolve_intent_entity")
        llm_called = False
        try:
            try:
                if intent_solution:
                    plan = self.planner.compile_solution_to_plan(
                        query=query,
                        entity=entity,
                        period=period,
                        intent_solution=intent_solution,
                        compare_entities=peers,
                        memory=memory,
                        state=state_for_plan,
                    )
                    if getattr(plan, "capability_plan", None):
                        cap_raw = dict(plan.capability_plan)
                    if getattr(plan, "research_procedure", None):
                        proc_raw = dict(plan.research_procedure)
                    state_for_plan["research_framework"] = framework_raw
                    state_for_plan["requirement_schema"] = schema_raw
                    state_for_plan["capability_plan"] = cap_raw
                    state_for_plan["research_procedure"] = proc_raw
                    # 可选润色 goal（结构冻结）
                    if self.model_router is not None:
                        try:
                            llm_plan = await self.planner._llm_plan(
                                state=state_for_plan,
                                entity=entity,
                                period=period,
                                memory=memory,
                            )
                            plan = self.planner._apply_llm_polish(plan, llm_plan)
                            llm_called = True
                        except Exception:  # noqa: BLE001
                            pass
                else:
                    plan = await self.planner.create_plan(
                        query=query,
                        entity=entity,
                        period=period,
                        memory=memory,
                        state=state_for_plan,
                    )
                    llm_called = bool(getattr(self.planner, "last_llm_called", False))
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"create_plan_fallback:{exc}")
                focus = list(
                    intent_solution.get("focus_areas")
                    or (state.get("intent") or {}).get("focus_areas")
                    or []
                )
                plan = self.planner.build_default_plan(
                    query=query,
                    entity=entity,
                    period=period,
                    memory=memory,
                    focus_areas=focus,
                    compare_entities=peers,
                )
                llm_called = False
        finally:
            reset_llm_node(token)

        for item in list(plan.required_information or []):
            if str(item).startswith("task_budget_trimmed:"):
                warnings.append(str(item))

        if getattr(plan, "capability_plan", None):
            cap_raw = dict(plan.capability_plan)
        if getattr(plan, "research_procedure", None):
            proc_raw = dict(plan.research_procedure)
        if not framework_raw:
            framework_raw = dict(state.get("research_framework") or {})
        if not schema_raw:
            schema_raw = dict(state.get("requirement_schema") or {})

        task_status = {t.id: TaskStatus.PENDING.value for t in plan.tasks}
        for task in plan.tasks:
            if task.method == "blocked_no_capability" or (
                not task.capability_id and str(task.id).startswith("cap_blocked")
            ):
                task_status[task.id] = TaskStatus.BLOCKED.value
                warnings.append(f"blocked_no_capability:{task.id}")
        from financial_agent.research.procedure import propagate_blocked

        task_status = propagate_blocked(proc_raw, task_status)
        prev = dict(state.get("task_status") or {})
        if unanswered and replan_count > 0:
            for tid, status in prev.items():
                if tid in task_status and status in {
                    TaskStatus.SUCCEEDED.value,
                    TaskStatus.FAILED.value,
                    TaskStatus.SKIPPED.value,
                    TaskStatus.BLOCKED.value,
                }:
                    task_status[tid] = status
        else:
            for tid, status in prev.items():
                if status == TaskStatus.SUCCEEDED.value and tid in task_status:
                    task_status[tid] = status

        has_pending = any(st == TaskStatus.PENDING.value for st in task_status.values())
        if unanswered and replan_count > 0 and not has_pending:
            try:
                plan = self.planner.build_gap_plan(
                    query=query,
                    entity=entity,
                    period=period,
                    unanswered_aspects=unanswered,
                    existing=plan,
                    replan_index=replan_count,
                    missing_fields=list(
                        (state.get("metadata") or {}).get("missing_fields") or []
                    ),
                    research_procedure=proc_raw,
                    task_status=dict(task_status or {}),
                )
                advice_goals = list(
                    (state.get("replan_advice") or {}).get("suggested_retrieval_goals")
                    or []
                )
                if advice_goals:
                    plan = self.planner._apply_replan_goal_hints(plan, advice_goals)
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"gap_plan_fallback:{exc}")
                plan = self.planner.build_default_plan(
                    query=query,
                    entity=entity,
                    period=period,
                    memory=memory,
                    focus_areas=list(
                        (state.get("intent") or {}).get("focus_areas") or []
                    ),
                    requirement_schema=schema_raw,
                    research_framework=framework_raw,
                    capability_plan=cap_raw,
                )
            task_status = {t.id: TaskStatus.PENDING.value for t in plan.tasks}
            for task in plan.tasks:
                if task.method == "blocked_no_capability" or (
                    not task.capability_id and str(task.id).startswith("cap_blocked")
                ):
                    task_status[task.id] = TaskStatus.BLOCKED.value
            for tid, status in prev.items():
                if tid in task_status and status in {
                    TaskStatus.SUCCEEDED.value,
                    TaskStatus.FAILED.value,
                    TaskStatus.SKIPPED.value,
                    TaskStatus.BLOCKED.value,
                }:
                    task_status[tid] = status
            if getattr(plan, "capability_plan", None):
                cap_raw = dict(plan.capability_plan)
            if getattr(plan, "research_procedure", None):
                proc_raw = dict(plan.research_procedure)

        meta = dict(state.get("metadata") or {})
        intent_ctx = getattr(self.planner, "last_intent_context_result", None)
        if intent_ctx is not None:
            meta["context_intent_planner"] = intent_ctx.to_metadata(
                prompt_version=INTENT_PLANNER_PROMPT.version
            )
        planner_context = getattr(self.planner, "last_context_result", None)
        if planner_context is not None:
            meta["context_planner"] = planner_context.to_metadata(
                prompt_version=PLANNER_PROMPT.version
            )
        meta["llm_called"] = llm_called or bool(
            getattr(self.planner, "last_intent_context_result", None)
        )
        meta["research_plan"] = plan.model_dump()
        meta["capability_plan"] = cap_raw
        meta["research_procedure"] = proc_raw
        node_status["planning"] = "done"

        dim_metrics: list[str] = []
        for dim in framework_raw.get("dimensions") or []:
            if isinstance(dim, dict):
                dim_metrics.extend(list(dim.get("required_metrics") or []))
        for task in plan.tasks:
            if task.type.value in {"calculation", "financial_analysis"} and dim_metrics:
                criteria = list(task.completion_criteria or [])
                tag = f"framework_metrics:{','.join(dim_metrics[:8])}"
                if tag not in criteria:
                    criteria.append(tag)
                task.completion_criteria = criteria

        requirement = (
            plan.requirement.model_dump()
            if plan.requirement is not None
            else dict(state_for_plan.get("requirement") or {})
        )
        if not requirement and schema_raw:
            requirement = requirements_to_summary(schema_raw).model_dump()

        return {
            "entity": entity.model_dump(),
            "context": agent_ctx.model_dump(),
            "plan": plan.model_dump(),
            "requirement": requirement,
            "research_framework": framework_raw
            or dict(state.get("research_framework") or {}),
            "requirement_schema": schema_raw
            or dict(state.get("requirement_schema") or {}),
            "capability_plan": cap_raw,
            "research_procedure": proc_raw,
            "task_status": task_status,
            "current_task_id": None,
            "metadata": meta,
            "node_domain_status": node_status,
            "warnings": warnings,
            "report": None,
            "verification": None,
            "gate_action": None,
            "needs_research": True,
        }

    async def resolve_intent_entity(self, state: FinancialAgentState) -> dict[str, Any]:
        """实体解析 + LLM 意图方案 + 确定性编译任务（合并原 create_plan）。"""
        query = str(state.get("query") or "")
        base_ctx = dict(state.get("context") or {})
        resolved = await self._resolve_entity_fields(state)
        warnings = list(resolved["warnings"])
        node_status = dict(resolved["node_domain_status"])
        entity = resolved["entity"]
        period = resolved["period"]
        compare_entities = list(resolved["compare_entities"] or [])
        entity_error = resolved["entity_error"]
        run_status = resolved["run_status"]

        # Intent 优先：即使实体失败也先判定 needs_research（概念题可直答）
        state_for_intent = dict(state)
        state_for_intent["entity"] = entity
        state_for_intent["analysis_period"] = period
        state_for_intent["compare_entities"] = compare_entities
        state_for_intent["context"] = base_ctx
        entity_ref: EntityRef | None = None
        if isinstance(entity, dict) and entity.get("name"):
            try:
                entity_ref = EntityRef.model_validate(entity)
            except Exception:  # noqa: BLE001
                entity_ref = EntityRef(name=str(entity.get("name")))
        period_ref = DateRange.model_validate(period or {})
        token = set_llm_node("resolve_intent_entity")
        try:
            intent_solution = await self.planner.resolve_intent_solution(
                query=query,
                state=state_for_intent,
                entity=entity_ref,
                period=period_ref,
            )
        finally:
            reset_llm_node(token)

        if not intent_solution.get("needs_research"):
            # 直答路径：entity_error 不强制 failed；limitations 注明无公司主体
            payload = self._intent_context_payload(
                query=query,
                entity=entity,
                compare_entities=compare_entities,
                period=period,
                intent_solution=intent_solution,
            )
            node_status["planning"] = "skipped_direct"
            direct = str(intent_solution.get("direct_answer") or "").strip()
            limitations: list[str] = []
            if entity_error:
                limitations.append(f"无公司主体（{entity_error}）；本题按概念直答")
                warnings.append(f"direct_answer_without_entity:{entity_error}")
            return {
                "entity": payload["entity"] if payload["entity"].get("name") else entity,
                "compare_entities": payload["compare_entities"],
                "analysis_period": payload["analysis_period"],
                "intent": payload["intent"],
                "requirement": payload["requirement"],
                "research_framework": payload.get("research_framework") or {},
                "requirement_schema": payload.get("requirement_schema") or {},
                "capability_plan": payload.get("capability_plan") or {},
                "research_procedure": payload.get("research_procedure") or {},
                "context": {**base_ctx, "intent_context": payload["intent_context"]},
                "warnings": warnings,
                # 直答不把实体失败带入终态硬失败
                "entity_error": None,
                "node_domain_status": node_status,
                "needs_research": False,
                "intent_solution": intent_solution,
                "plan": {
                    "entity": (entity or {}).get("name") or "",
                    "ticker": (entity or {}).get("ticker"),
                    "period": (period or {}).get("label"),
                    "tasks": [],
                    "execution_order": [],
                },
                "task_status": {},
                "current_task_id": None,
                "run_status": "completed",
                "final_answer": direct,
                "report": {
                    "title": "直接回答",
                    "executive_summary": direct,
                    "sections": [
                        {"title": "问题回答", "content": direct, "claims": []}
                    ],
                    "limitations": limitations,
                    "unanswered_aspects": [],
                    "status": "completed",
                },
                "metadata": {
                    "llm_called": self.model_router is not None,
                    "direct_answer": True,
                    "entity_resolve_soft_fail": bool(entity_error),
                    "context_intent_planner": (
                        self.planner.last_intent_context_result.to_metadata(
                            prompt_version=INTENT_PLANNER_PROMPT.version
                        )
                        if self.planner.last_intent_context_result is not None
                        else None
                    ),
                },
            }

        if entity_error or run_status == "failed":
            # 需要研究但无实体：保持 failed
            payload = self._intent_context_payload(
                query=query,
                entity=entity,
                compare_entities=compare_entities,
                period=period,
                intent_solution=intent_solution,
            )
            node_status["planning"] = "skipped"
            err_msg = f"无法解析研究主体：{entity_error}"
            out: dict[str, Any] = {
                "entity": payload["entity"] if payload["entity"].get("name") else entity,
                "compare_entities": payload["compare_entities"],
                "analysis_period": payload["analysis_period"],
                "intent": payload["intent"],
                "requirement": payload["requirement"],
                "research_framework": payload.get("research_framework") or {},
                "requirement_schema": payload.get("requirement_schema") or {},
                "capability_plan": payload.get("capability_plan") or {},
                "research_procedure": payload.get("research_procedure") or {},
                "context": {**base_ctx, "intent_context": payload["intent_context"]},
                "warnings": warnings,
                "retry_count": int(state.get("retry_count") or 0),
                "entity_error": entity_error,
                "node_domain_status": node_status,
                "needs_research": True,
                "intent_solution": intent_solution,
                "plan": {
                    "entity": (entity or {}).get("name") or "",
                    "ticker": (entity or {}).get("ticker"),
                    "period": None,
                    "tasks": [],
                    "execution_order": [],
                },
                "task_status": {},
                "current_task_id": None,
                "run_status": "failed",
                "final_answer": err_msg,
                "report": {
                    "title": "无法完成研究",
                    "executive_summary": err_msg,
                    "sections": [
                        {"title": "问题回答", "content": err_msg, "claims": []}
                    ],
                    "limitations": [str(entity_error)],
                    "unanswered_aspects": [],
                    "status": "degraded",
                },
                "verification": {
                    "passed": False,
                    "issues": [{"code": "entity_error", "message": str(entity_error)}],
                },
            }
            if not resolved["keep_ledgers"]:
                out.update(self._empty_ledgers())
            return out

        payload = self._intent_context_payload(
            query=query,
            entity=entity,
            compare_entities=compare_entities,
            period=period,
            intent_solution=intent_solution,
        )
        merged_state: dict[str, Any] = {
            **dict(state),
            "entity": payload["entity"] if payload["entity"].get("name") else entity,
            "compare_entities": payload["compare_entities"],
            "analysis_period": payload["analysis_period"],
            "intent": payload["intent"],
            "requirement": payload["requirement"],
            "research_framework": payload.get("research_framework") or {},
            "requirement_schema": payload.get("requirement_schema") or {},
            "capability_plan": payload.get("capability_plan") or {},
            "research_procedure": payload.get("research_procedure") or {},
            "context": {**base_ctx, "intent_context": payload["intent_context"]},
            "warnings": warnings,
            "entity_error": None,
            "node_domain_status": node_status,
            "intent_solution": intent_solution,
            "needs_research": True,
        }
        plan_out = await self._materialize_research_plan(merged_state)
        plan_out.update(
            {
                "entity": merged_state["entity"],
                "compare_entities": merged_state["compare_entities"],
                "analysis_period": merged_state["analysis_period"],
                "intent": merged_state["intent"],
                "intent_solution": intent_solution,
                "needs_research": True,
                "entity_error": None,
            }
        )
        # 保留 intent_context 与 enrich 后的 context
        if plan_out.get("context"):
            plan_out["context"] = {
                **merged_state["context"],
                **dict(plan_out.get("context") or {}),
            }
        if not plan_out.get("research_framework"):
            plan_out["research_framework"] = merged_state["research_framework"]
        if not plan_out.get("requirement_schema"):
            plan_out["requirement_schema"] = merged_state["requirement_schema"]
        return plan_out

    async def create_plan(self, state: FinancialAgentState) -> dict[str, Any]:
        """兼容测试：委托 _materialize_research_plan（图中已移除该节点）。"""
        return await self._materialize_research_plan(state)

    async def finalize_direct_answer(
        self, state: FinancialAgentState
    ) -> dict[str, Any]:
        """非 research 短路：固化 final_answer / report。"""
        solution = dict(state.get("intent_solution") or {})
        entity_error = state.get("entity_error")
        needs_research = state.get("needs_research")
        # needs_research=false：概念直答，entity_error 不强制 failed
        direct_ok = needs_research is False or bool(solution.get("direct_answer"))
        direct = str(
            state.get("final_answer")
            or solution.get("direct_answer")
            or (
                "无法解析研究主体：" + str(entity_error)
                if entity_error and not direct_ok
                else "暂无法直接回答。"
            )
        ).strip()
        report = dict(state.get("report") or {})
        hard_entity_fail = bool(entity_error) and needs_research is not False
        if not report:
            limitations = []
            if entity_error and needs_research is False:
                limitations.append(f"无公司主体（{entity_error}）；本题按概念直答")
            elif entity_error:
                limitations.append(str(entity_error))
            report = {
                "title": "无法完成研究" if hard_entity_fail else "直接回答",
                "executive_summary": direct,
                "sections": [{"title": "问题回答", "content": direct, "claims": []}],
                "limitations": limitations,
                "unanswered_aspects": [],
                "status": "degraded" if hard_entity_fail else "completed",
            }
        node_status = dict(state.get("node_domain_status") or {})
        node_status["quality_gate"] = "skipped_direct"
        verification = state.get("verification")
        if hard_entity_fail and verification is None:
            verification = {
                "passed": False,
                "issues": [{"code": "entity_error", "message": str(entity_error)}],
            }
        return {
            "final_answer": direct,
            "output": direct,
            "report": report,
            "verification": verification,
            "run_status": "failed" if hard_entity_fail else "completed",
            "gate_action": "failed" if hard_entity_fail else "pass",
            "needs_research": False if not hard_entity_fail else needs_research,
            "node_domain_status": node_status,
            "metadata": {
                **dict(state.get("metadata") or {}),
                "llm_called": False,
                "direct_answer": True,
            },
        }

    async def select_ready_tasks(self, state: FinancialAgentState) -> dict[str, Any]:
        plan = ResearchPlan.model_validate(state.get("plan") or {"entity": "", "tasks": []})
        task_status = dict(state.get("task_status") or {})
        ready = self.engine.ready_tasks(plan, task_status)
        if not ready:
            return {"current_task_id": None}
        task = ready[0]
        task_status[task.id] = TaskStatus.READY.value
        return {
            "current_task_id": task.id,
            "task_status": task_status,
        }

    async def execute_task(self, state: FinancialAgentState) -> dict[str, Any]:
        plan = ResearchPlan.model_validate(state.get("plan") or {"entity": "", "tasks": []})
        task_id = state.get("current_task_id")
        if not task_id:
            return {"metadata": {"execute": "noop", "llm_called": False}}
        task = next(t for t in plan.tasks if t.id == task_id)
        task_status = dict(state.get("task_status") or {})
        task_status[task.id] = TaskStatus.RUNNING.value
        # 任务的 filters 优先（双公司对比各自 ticker）
        rf = dict(task.retrieval_filters or {})
        entity = (
            str(rf.get("company") or "").strip()
            or (state.get("entity") or {}).get("name")
            or plan.entity
        )
        ticker = (
            str(rf.get("ticker") or "").strip()
            or (state.get("entity") or {}).get("ticker")
            or plan.ticker
        )
        period = str(rf.get("period") or "") or plan.period
        evidence_objs = [
            Evidence.model_validate(e) for e in (state.get("evidence_ledger") or [])
        ]
        evidence_ids = [e.id for e in evidence_objs]

        agent_ctx = dict(state.get("context") or {})
        task_context = {
            "task": task.model_dump(),
            "objective": task.objective or task.goal,
            "required_tools": list(task.required_tools or []),
            "required_rag": list(task.required_rag or []),
            "input_context": dict(task.input_context or {}),
            "expected_output": list(task.expected_output or task.metrics or []),
            "entity": entity,
            "ticker": ticker,
            "period": period,
            "intent_context": agent_ctx.get("intent_context") or {},
            "retrieval_context": agent_ctx.get("retrieval_context") or {},
            "available_tools": agent_ctx.get("tool_context") or {},
        }

        meta = dict(state.get("metadata") or {})
        meta["task_context"] = task_context
        meta["llm_called"] = False
        search_query = None
        route = task.type.value if hasattr(task.type, "value") else str(task.type)
        if route in {"retrieval", "research"}:
            intent = state.get("intent") or {}
            topic = rf.get("topic")
            focus = [str(topic)] if topic else list(intent.get("focus_areas") or [])
            peer_names: list[str] = []
            if topic in {"peer_compare", "peer_comparison", "competition"}:
                raw_peers = (
                    state.get("compare_entities")
                    or intent.get("compare_entities")
                    or []
                )
                for peer in raw_peers:
                    if isinstance(peer, dict) and peer.get("name"):
                        peer_names.append(str(peer["name"]))
            search_query = build_search_query(
                entity=str(entity or ""),
                user_query=str(state.get("query") or ""),
                task_goal=str(task.goal or ""),
                focus_areas=focus,
                peer_names=peer_names,
            )
            meta["retrieval_request"] = {
                "query": search_query,
                "entity": entity,
                "ticker": ticker,
                "filters": rf,
            }

        claim_objs = [
            Claim.model_validate(c) for c in (state.get("claims") or [])
        ]

        # Capability 校验：无能力 / 路由不一致 → BLOCKED，不得 succeeded
        from financial_agent.executor.router import route_task_type
        from financial_agent.research.capabilities import get_default_registry

        registry = get_default_registry()
        if task.method == "blocked_no_capability" or (
            not task.capability_id and str(task.id).startswith("cap_blocked")
        ):
            task_status[task.id] = TaskStatus.BLOCKED.value
            return {
                "task_status": task_status,
                "current_task_id": None,
                "warnings": list(state.get("warnings") or [])
                + ["error_code:no_capability_available"],
                "metadata": {
                    **meta,
                    "blocked_reason": "no_capability_available",
                    "missing_requirements": list(task.requirement_ids or []),
                },
            }
        if task.capability_id:
            cap = registry.get(task.capability_id)
            if cap is None:
                task_status[task.id] = TaskStatus.BLOCKED.value
                return {
                    "task_status": task_status,
                    "current_task_id": None,
                    "warnings": list(state.get("warnings") or [])
                    + [f"error_code:unknown_capability:{task.capability_id}"],
                    "metadata": {
                        **meta,
                        "blocked_reason": "unknown_capability",
                        "missing_requirements": list(task.requirement_ids or []),
                    },
                }
            expected_route = route_task_type(task.type)
            if task.executor and task.executor != expected_route:
                task_status[task.id] = TaskStatus.BLOCKED.value
                return {
                    "task_status": task_status,
                    "current_task_id": None,
                    "warnings": list(state.get("warnings") or [])
                    + [
                        "error_code:executor_mismatch:"
                        f"{task.executor}!={expected_route}"
                    ],
                    "metadata": {
                        **meta,
                        "blocked_reason": "executor_mismatch",
                        "missing_requirements": list(task.requirement_ids or []),
                    },
                }

        result = await self.engine.execute_task(
            task,
            ctx=self.ctx,
            entity=entity,
            ticker=ticker,
            period=period,
            evidence_ids=evidence_ids,
            evidence=evidence_objs,
            claims=claim_objs,
            search_query=search_query,
        )
        if route in {"retrieval", "research"} and (
            state.get("requirement_schema") or state.get("requirement")
        ):
            from financial_agent.verification.evidence_completeness import (
                audit_requirement_schema,
            )

            if state.get("requirement_schema"):
                completeness = audit_requirement_schema(
                    state.get("requirement_schema"),
                    [*evidence_objs, *result.evidence],
                    list(state.get("calculations") or []),
                    list(state.get("facts") or []),
                ).model_dump()
            else:
                completeness = audit_evidence_completeness(
                    state.get("requirement"),
                    [*evidence_objs, *result.evidence],
                    list(state.get("calculations") or []),
                ).model_dump()
            result.metadata["coverage"] = completeness["coverage"]
            result.metadata["missing_fields"] = completeness["missing_fields"]
            result.metadata["completion"] = (
                "complete"
                if completeness["coverage"]["complete"]
                else ("partial" if result.evidence else "incomplete")
            )
            # 有证据但字段不全：不把成功伪装成需求已满足
            if result.success and result.metadata["completion"] != "complete":
                result.warnings = list(result.warnings or []) + [
                    f"missing_data:{result.metadata['completion']}"
                ]
        meta["last_task_result"] = result.model_dump()
        return {
            "task_status": task_status,
            "metadata": meta,
        }

    async def merge_task_result(self, state: FinancialAgentState) -> dict[str, Any]:
        meta = dict(state.get("metadata") or {})
        raw = meta.get("last_task_result")
        task_status = dict(state.get("task_status") or {})
        node_status = dict(state.get("node_domain_status") or {})
        if not raw:
            return {}
        result = TaskResult.model_validate(raw)
        plan_for_empty = ResearchPlan.model_validate(
            state.get("plan") or {"entity": "", "tasks": []}
        )
        bound_task = next(
            (t for t in plan_for_empty.tasks if t.id == result.task_id), None
        )
        # 盖章 lineage：claims/calcs → procedure_step_id / task_id（先于 ledger 合并）
        if bound_task is not None:
            step_id = bound_task.procedure_step_id
            tid = bound_task.id
            stamped_claims = []
            for claim in result.claims or []:
                meta_c = dict(claim.metadata or {})
                meta_c.setdefault("task_id", tid)
                if step_id:
                    meta_c.setdefault("procedure_step_id", step_id)
                stamped_claims.append(
                    claim.model_copy(update={"metadata": meta_c})
                )
            stamped_calcs = []
            for calc in result.calculations or []:
                meta_c = dict(calc.metadata or {})
                meta_c.setdefault("task_id", tid)
                if step_id:
                    meta_c.setdefault("procedure_step_id", step_id)
                stamped_calcs.append(
                    calc.model_copy(update={"metadata": meta_c})
                )
            result = result.model_copy(
                update={"claims": stamped_claims, "calculations": stamped_calcs}
            )
        ledger = EvidenceLedger()
        ledger.add_evidence(
            [Evidence.model_validate(e) for e in (state.get("evidence_ledger") or [])]
        )
        ledger.add_calculations(
            [CalculationResult.model_validate(c) for c in (state.get("calculations") or [])]
        )
        ledger.add_claims([Claim.model_validate(c) for c in (state.get("claims") or [])])
        ledger.merge_task_result(result)
        # 禁止空成功：有 requirement/capability 绑定却无任何产出
        if (
            result.success
            and bound_task is not None
            and (bound_task.capability_id or bound_task.requirement_ids)
            and not result.evidence
            and not result.calculations
            and not result.claims
            and not result.peer_matrices
        ):
            result = result.model_copy(
                update={
                    "success": False,
                    "error": result.error or "empty_task_output",
                    "warnings": list(result.warnings or [])
                    + ["error_code:empty_success_forbidden"],
                }
            )
        # 定性检索：证据存在但不覆盖主题 → 失败
        if (
            result.success
            and bound_task is not None
            and str(bound_task.capability_id or "") == "qualitative_topic_research"
            and result.evidence
        ):
            from financial_agent.research.procedure.topic_coverage import (
                evidence_covers_topics,
                topics_for_step,
            )

            topic = str((bound_task.retrieval_filters or {}).get("topic") or "")
            topics = topics_for_step(
                step_id=str(bound_task.procedure_step_id or bound_task.id),
                input_requirements=[topic] if topic else [],
                capability_id=bound_task.capability_id,
            )
            if topics and not evidence_covers_topics(list(result.evidence), topics):
                result = result.model_copy(
                    update={
                        "success": False,
                        "error": result.error or "qualitative_topic_uncovered",
                        "warnings": list(result.warnings or [])
                        + ["error_code:qualitative_topic_uncovered"],
                    }
                )
                # 结构化定性缺口，供 gaps / replan 定向补洞
                topic0 = topics[0]
                qgap = {
                    "code": "qualitative_topic_uncovered",
                    "gap_type": "data",
                    "topic": topic0,
                    "metric": topic0,
                    "step_id": str(bound_task.procedure_step_id or ""),
                    "method": topic0,
                    "reason": "qualitative_topic_uncovered",
                }
                gaps = list(meta.get("qualitative_gaps") or [])
                gaps.append(qgap)
                meta["qualitative_gaps"] = gaps
                mf = list(meta.get("missing_fields") or [])
                mf.append(qgap)
                meta["missing_fields"] = mf
        task_status[result.task_id] = (
            TaskStatus.SUCCEEDED.value if result.success else TaskStatus.FAILED.value
        )
        # Procedure 依赖传播：前置失败 → 下游 BLOCKED（不依赖者可继续）
        from financial_agent.research.procedure import propagate_blocked

        task_status = propagate_blocked(
            state.get("research_procedure")
            or (state.get("plan") or {}).get("research_procedure")
            or {},
            task_status,
        )
        # 失败任务的依赖下游标记 skipped
        if not result.success:
            plan = ResearchPlan.model_validate(
                state.get("plan") or {"entity": "", "tasks": []}
            )
            failed = {result.task_id}
            changed = True
            while changed:
                changed = False
                for task in plan.tasks:
                    if task_status.get(task.id) in {
                        TaskStatus.SUCCEEDED.value,
                        TaskStatus.FAILED.value,
                        TaskStatus.SKIPPED.value,
                    }:
                        continue
                    if any(dep in failed for dep in task.depends):
                        task_status[task.id] = TaskStatus.SKIPPED.value
                        failed.add(task.id)
                        changed = True
            # domain UI 节点
            task = next((t for t in plan.tasks if t.id == result.task_id), None)
            ttype = (
                task.type.value
                if task and hasattr(task.type, "value")
                else str(getattr(task, "type", ""))
            )
            if ttype in {"retrieval", "research"}:
                node_status["retrieval"] = "failed"
                node_status["financial_analysis"] = "skipped"
                node_status["valuation"] = "skipped"
            elif ttype in {"calculation", "financial_analysis"}:
                node_status["financial_analysis"] = "failed"
                node_status["valuation"] = "skipped"
            elif ttype == "analysis":
                # 定性分析失败不拖垮估值
                node_status.setdefault("retrieval", node_status.get("retrieval") or "done")
            elif ttype == "valuation":
                node_status["valuation"] = "failed"
        else:
            plan = ResearchPlan.model_validate(
                state.get("plan") or {"entity": "", "tasks": []}
            )
            task = next((t for t in plan.tasks if t.id == result.task_id), None)
            ttype = (
                task.type.value
                if task and hasattr(task.type, "value")
                else str(getattr(task, "type", ""))
            )
            if ttype in {"retrieval", "research"}:
                # 多检索任务：一次成功即 done，后续 skipped 不得覆盖
                if node_status.get("retrieval") != "failed":
                    node_status["retrieval"] = "done"
            elif ttype in {"calculation", "financial_analysis"}:
                node_status["financial_analysis"] = "done"
            elif ttype == "analysis":
                node_status.setdefault("retrieval", "done")
            elif ttype == "valuation":
                node_status["valuation"] = "done"

        warnings = list(state.get("warnings") or [])
        warnings.extend(result.warnings)
        if result.error and not result.success:
            warnings.append(result.error)
        meta.pop("last_task_result", None)
        payload = ledger.to_state_payload()

        # 回写 RequirementItem 生命周期状态
        schema_out = dict(state.get("requirement_schema") or {})
        req_rows = list(schema_out.get("requirements") or [])
        req_ids = set((bound_task.requirement_ids if bound_task else None) or [])
        if req_ids and req_rows:
            next_status = "failed"
            if result.success:
                next_status = (
                    "fact_available"
                    if (result.calculations or payload.get("facts"))
                    else "executed"
                )
            updated_rows = []
            for row in req_rows:
                if isinstance(row, dict) and row.get("id") in req_ids:
                    updated_rows.append({**row, "status": next_status})
                else:
                    updated_rows.append(row)
            schema_out["requirements"] = updated_rows

        return {
            **payload,
            "task_status": task_status,
            "warnings": warnings,
            "metadata": meta,
            "current_task_id": None,
            "node_domain_status": node_status,
            "requirement_schema": schema_out,
        }

    async def annotate_evidence(self, state: FinancialAgentState) -> dict[str, Any]:
        """规则标注 Evidence；长文定性可轻量 LLM 补标签。"""
        from financial_agent.evidence.annotate import (
            annotate_evidence_rules,
            enrich_annotations_with_llm,
        )

        evidence = list(state.get("evidence_ledger") or [])
        updated, annotations = annotate_evidence_rules(evidence)
        router = self.model_router or getattr(self.planner, "model_router", None)
        warnings = list(state.get("warnings") or [])
        meta = dict(state.get("metadata") or {})
        if router is not None and annotations:
            try:
                annotations = await enrich_annotations_with_llm(
                    model_router=router,
                    model_alias=self.model_alias,
                    evidence=updated,
                    annotations=annotations,
                )
            except Exception:  # noqa: BLE001
                tag = "annotate_llm_enrich_failed"
                if tag not in warnings:
                    warnings.append(tag)
                meta[tag] = True
        node_status = dict(state.get("node_domain_status") or {})
        node_status["annotate_evidence"] = "done" if annotations else "empty"
        meta["evidence_annotation_count"] = len(annotations)
        return {
            "evidence_ledger": updated,
            "evidence_annotations": annotations,
            "warnings": warnings,
            "metadata": meta,
            "node_domain_status": node_status,
        }

    async def emit_analysis_signals(self, state: FinancialAgentState) -> dict[str, Any]:
        """确定性 Fact/Calc → AnalysisSignal → Analytical Claim（+ Scenario）。"""
        from financial_agent.evidence.claim_factory import format_signal_claim
        from financial_agent.signals import emit_signals_and_scenarios

        intent = dict(state.get("intent") or {})
        focus = list(intent.get("focus_areas") or [])
        if not focus:
            sol = dict(state.get("intent_solution") or {})
            focus = list(sol.get("focus_areas") or [])
        annotations = list(state.get("evidence_annotations") or [])
        signals, scenarios, signal_lims = emit_signals_and_scenarios(
            facts=list(state.get("facts") or []),
            calculations=list(state.get("calculations") or []),
            evidence=list(state.get("evidence_ledger") or []),
            focus_areas=focus,
            annotations=annotations,
        )
        existing = [Claim.model_validate(c) for c in (state.get("claims") or [])]
        # 去掉上一轮 analytical（replan 后重建），保留 numeric/text
        kept = [
            c
            for c in existing
            if c.claim_type != "analytical"
            and (c.metadata or {}).get("source") != "analysis_signal"
        ]
        analytical = [format_signal_claim(s) for s in signals]
        node_status = dict(state.get("node_domain_status") or {})
        node_status["analysis_signals"] = "done" if signals else "empty"
        meta = dict(state.get("metadata") or {})
        meta["analysis_signal_count"] = len(signals)
        meta["scenario_count"] = len(scenarios)
        meta["signal_limitations"] = list(signal_lims)
        warnings = list(state.get("warnings") or [])
        for lim in signal_lims:
            tag = f"signal:{lim}"
            if tag not in warnings:
                warnings.append(tag)
        return {
            "analysis_signals": [s.model_dump() for s in signals],
            "scenarios": [s.model_dump() for s in scenarios],
            "signal_limitations": list(signal_lims),
            "claims": [c.model_dump() for c in (kept + analytical)],
            "warnings": warnings,
            "metadata": meta,
            "node_domain_status": node_status,
        }

    async def infer_research_drivers(self, state: FinancialAgentState) -> dict[str, Any]:
        """Signal → Driver → Mechanism → Impact（规则主路径，可选 LLM 润色）。"""
        from financial_agent.signals.driver_layer import (
            build_research_drivers,
            enrich_drivers_with_llm,
        )

        drivers = build_research_drivers(
            signals=list(state.get("analysis_signals") or []),
            annotations=list(state.get("evidence_annotations") or []),
            signal_limitations=list(state.get("signal_limitations") or []),
        )
        router = self.model_router or getattr(self.planner, "model_router", None)
        warnings = list(state.get("warnings") or [])
        meta = dict(state.get("metadata") or {})
        if router is not None and drivers:
            try:
                drivers = await enrich_drivers_with_llm(
                    model_router=router,
                    model_alias=self.model_alias,
                    drivers=drivers,
                    evidence=list(state.get("evidence_ledger") or []),
                )
            except Exception:  # noqa: BLE001
                tag = "drivers_llm_enrich_failed"
                if tag not in warnings:
                    warnings.append(tag)
                meta[tag] = True
        node_status = dict(state.get("node_domain_status") or {})
        node_status["research_drivers"] = "done" if drivers else "empty"
        meta["research_driver_count"] = len(drivers)
        return {
            "research_drivers": [d.model_dump() for d in drivers],
            "warnings": warnings,
            "metadata": meta,
            "node_domain_status": node_status,
        }

    async def compose_research_thesis(self, state: FinancialAgentState) -> dict[str, Any]:
        """拼装研究逻辑与 Stress Test；用 drivers + thesis risks 刷新情景。"""
        from financial_agent.signals.scenarios import build_scenarios
        from financial_agent.thesis import compose_research_thesis as compose_thesis

        intent = dict(state.get("intent") or {})
        focus = list(intent.get("focus_areas") or [])
        if not focus:
            sol = dict(state.get("intent_solution") or {})
            focus = list(sol.get("focus_areas") or [])
        signals = list(state.get("analysis_signals") or [])
        annotations = list(state.get("evidence_annotations") or [])
        research_drivers = list(state.get("research_drivers") or [])
        meta = dict(state.get("metadata") or {})
        thesis, counter = compose_thesis(
            signals=signals,
            annotations=annotations,
            facts=list(state.get("facts") or []),
            focus_areas=focus,
            research_drivers=research_drivers,
            signal_limitations=list(state.get("signal_limitations") or []),
            qualitative_gaps=list(meta.get("qualitative_gaps") or []),
        )
        scenarios = list(state.get("scenarios") or [])
        if signals and thesis is not None:
            scenarios = [
                s.model_dump()
                for s in build_scenarios(
                    signals,
                    focus_areas=focus,
                    annotations=annotations,
                    thesis_risks=list(thesis.risks or []),
                    research_drivers=research_drivers,
                )
            ]
        node_status = dict(state.get("node_domain_status") or {})
        node_status["research_thesis"] = "done" if thesis is not None else "empty"
        meta["has_research_thesis"] = thesis is not None
        meta["counter_challenge_count"] = len(counter.challenges or [])
        meta["validation_question_count"] = len(
            (thesis.validation_questions if thesis else []) or []
        )
        return {
            "research_thesis": thesis.model_dump() if thesis is not None else None,
            "counter_check": counter.model_dump(),
            "scenarios": scenarios,
            "metadata": meta,
            "node_domain_status": node_status,
        }

    async def generate_report_node(self, state: FinancialAgentState) -> dict[str, Any]:
        plan = ResearchPlan.model_validate(state.get("plan") or {"entity": "", "tasks": []})
        claims = [Claim.model_validate(c) for c in (state.get("claims") or [])]
        evidence = [Evidence.model_validate(e) for e in (state.get("evidence_ledger") or [])]
        calculations = [
            CalculationResult.model_validate(c) for c in (state.get("calculations") or [])
        ]
        analysis_signals = list(state.get("analysis_signals") or [])
        scenarios = list(state.get("scenarios") or [])
        research_drivers = list(state.get("research_drivers") or [])
        research_thesis = state.get("research_thesis")
        counter_check = state.get("counter_check")
        limitations = list(state.get("warnings") or [])
        for lim in state.get("signal_limitations") or []:
            note = f"分析信号缺口：{lim}"
            if note not in limitations:
                limitations.append(note)
        task_status = dict(state.get("task_status") or {})
        meta = dict(state.get("metadata") or {})
        user_query = str(state.get("query") or "")
        intent = dict(state.get("intent") or {})
        router = self.model_router or getattr(self.planner, "model_router", None)
        focus = list(intent.get("focus_areas") or [])
        require_calc = bool(
            {"growth", "profitability", "financials", "valuation"} & set(focus)
        )
        can_llm = bool(evidence) and (bool(calculations) or not require_calc)
        if router is not None and can_llm:
            try:
                report_context = self.context_engine.build(
                    REPORT_CONTEXT_POLICY,
                    ContextSource(
                        state=dict(state),
                        memory=(state.get("context") or {}).get("memory_context") or {},
                    ),
                )
                report = await generate_llm_report(
                    model_router=router,
                    model_alias=self.model_alias,
                    plan=plan,
                    claims=claims,
                    evidence=evidence,
                    calculations=calculations,
                    context_prompt=report_context.serialized,
                    limitations=limitations,
                    task_status=task_status,
                    user_query=user_query,
                    intent=intent,
                    research_procedure=state.get("research_procedure")
                    or plan.research_procedure
                    or {},
                    analysis_signals=analysis_signals,
                    scenarios=scenarios,
                    research_thesis=research_thesis
                    if isinstance(research_thesis, dict)
                    else None,
                    counter_check=counter_check
                    if isinstance(counter_check, dict)
                    else None,
                    research_drivers=research_drivers,
                )
                meta["context_report"] = report_context.to_metadata(
                    prompt_version=REPORT_PROMPT.version
                )
                meta["report_generator"] = "llm"
            except Exception as exc:  # noqa: BLE001
                # LLM 失败时回退模板，但保留数据硬约束
                limitations = limitations + [f"llm_report_failed:{exc}"]
                report = generate_report(
                    plan=plan,
                    claims=claims,
                    evidence=evidence,
                    calculations=calculations,
                    limitations=limitations,
                    task_status=task_status,
                    user_query=user_query,
                    intent=intent,
                    research_procedure=state.get("research_procedure")
                    or plan.research_procedure
                    or {},
                    analysis_signals=analysis_signals,
                    scenarios=scenarios,
                    research_thesis=research_thesis
                    if isinstance(research_thesis, dict)
                    else None,
                    counter_check=counter_check
                    if isinstance(counter_check, dict)
                    else None,
                    research_drivers=research_drivers,
                )
                meta["report_generator"] = "template_fallback"
        else:
            report = generate_report(
                plan=plan,
                claims=claims,
                evidence=evidence,
                calculations=calculations,
                limitations=limitations,
                task_status=task_status,
                user_query=user_query,
                intent=intent,
                research_procedure=state.get("research_procedure")
                or plan.research_procedure
                or {},
                analysis_signals=analysis_signals,
                scenarios=scenarios,
                research_thesis=research_thesis
                if isinstance(research_thesis, dict)
                else None,
                counter_check=counter_check if isinstance(counter_check, dict) else None,
                research_drivers=research_drivers,
            )
            meta["report_generator"] = (
                "template_degraded"
                if (not evidence or (require_calc and not calculations))
                else "template"
            )
        if meta.get("report_generator") != "llm":
            report, claims = ground_report_body(
                report,
                claims=claims,
                calculations=calculations,
                evidence=evidence,
                facts=list(state.get("facts") or []),
            )
        node_status = dict(state.get("node_domain_status") or {})
        node_status["report"] = (
            "degraded" if report.status == "degraded" else "done"
        )
        return {
            "report": report.model_dump(),
            "claims": [c.model_dump() for c in claims],
            "metadata": meta,
            "node_domain_status": node_status,
        }

    async def verify_report(self, state: FinancialAgentState) -> dict[str, Any]:
        claims = [Claim.model_validate(c) for c in (state.get("claims") or [])]
        evidence = [Evidence.model_validate(e) for e in (state.get("evidence_ledger") or [])]
        calculations = [
            CalculationResult.model_validate(c) for c in (state.get("calculations") or [])
        ]
        period = (state.get("plan") or {}).get("period")
        intent = dict(state.get("intent") or {})
        focus = list(intent.get("focus_areas") or [])
        require_calc = bool(
            {"growth", "profitability", "financials", "valuation"} & set(focus)
        )
        result = verify_claims(
            claims,
            evidence,
            calculations,
            period=period,
            task_status=dict(state.get("task_status") or {}),
            warnings=list(state.get("warnings") or []),
            require_calculations=require_calc,
        )
        meta = dict(state.get("metadata") or {})
        node_status = dict(state.get("node_domain_status") or {})
        if result.passed:
            node_status["verification"] = (
                "degraded" if result.warning_codes else "done"
            )
        else:
            node_status["verification"] = "failed"
        return {
            "verification": result.model_dump(),
            "metadata": meta,
            "node_domain_status": node_status,
        }

    async def quality_gate(self, state: FinancialAgentState) -> dict[str, Any]:
        verification = VerificationResult.model_validate(
            state.get("verification") or {"passed": False, "issues": []}
        )
        retry_count = int(state.get("retry_count") or 0)
        replan_count = int(state.get("replan_count") or 0)
        evidence = list(state.get("evidence_ledger") or [])
        calculations = list(state.get("calculations") or [])
        report_raw = state.get("report")
        from financial_agent.evidence.schemas import ResearchReport

        report = ResearchReport.model_validate(report_raw) if report_raw else None
        node_status = dict(state.get("node_domain_status") or {})
        intent = dict(state.get("intent") or {})
        focus = list(intent.get("focus_areas") or [])
        require_calc = bool(
            {"growth", "profitability", "financials", "valuation"} & set(focus)
        )
        meta = dict(state.get("metadata") or {})
        from financial_agent.verification.evidence_completeness import (
            audit_requirement_schema,
        )

        if state.get("requirement_schema"):
            completeness = audit_requirement_schema(
                state.get("requirement_schema"),
                evidence,
                calculations,
                list(state.get("facts") or []),
            ).model_dump()
        else:
            completeness = audit_evidence_completeness(
                state.get("requirement"),
                evidence,
                calculations,
            ).model_dump()
        meta["evidence_completeness"] = completeness
        meta["requirement_schema"] = state.get("requirement_schema") or {}
        meta["research_framework"] = state.get("research_framework") or {}

        from financial_agent.research.capabilities import audit_research_completeness

        research_completeness = audit_research_completeness(
            schema=state.get("requirement_schema") or {},
            capability_plan=state.get("capability_plan")
            or meta.get("capability_plan")
            or {},
            facts=list(state.get("facts") or []),
            missing_fields=list(completeness.get("missing_fields") or []),
        ).model_dump()
        meta["research_completeness"] = research_completeness
        meta["capability_plan"] = state.get("capability_plan") or meta.get(
            "capability_plan"
        ) or {}
        from financial_agent.research.procedure import audit_procedure_completion

        procedure_coverage = audit_procedure_completion(
            state.get("research_procedure") or meta.get("research_procedure") or {},
            task_status=dict(state.get("task_status") or {}),
            requirement_schema=state.get("requirement_schema") or {},
            facts=list(state.get("facts") or []),
            evidence=list(state.get("evidence_ledger") or []),
        ).model_dump()
        meta["procedure_completion"] = procedure_coverage
        meta["research_procedure"] = state.get("research_procedure") or {}
        unsupported_missing = [
            m
            for m in research_completeness.get("missing") or []
            if isinstance(m, dict) and m.get("reason") == "no_capability_available"
        ]

        # 将刚计算的审计写入 state.metadata，供 facts_coverage Provider 读取
        gate_state = dict(state)
        gate_state["metadata"] = dict(meta)

        if self.model_router is not None:
            try:
                gate_context = self.context_engine.build(
                    QUALITY_GATE_CONTEXT_POLICY,
                    ContextSource(
                        state=gate_state,
                        memory=(state.get("context") or {}).get("memory_context")
                        or {},
                    ),
                )
            except ContextBudgetError as exc:
                # 降级：仅 question + report（引擎裁剪仍失败时的兜底）
                from financial_agent.context.contracts import ContextBuildResult
                from financial_agent.context.contracts import ContextSpec
                from financial_agent.context.engine import serialize_context_items
                from financial_agent.context.providers.default import (
                    provide_candidate_answer,
                    provide_question,
                )

                warnings_budget = list(state.get("warnings") or [])
                warnings_budget.append(f"quality_gate_context_budget:{exc}")
                state = {**state, "warnings": warnings_budget}
                src = ContextSource(state=gate_state)
                q_items = provide_question(
                    src, ContextSpec("question", "question", "input", 100)
                )
                a_items = provide_candidate_answer(
                    src,
                    ContextSpec(
                        "candidate_answer",
                        "candidate_answer",
                        "answer",
                        99,
                        max_chars=4500,
                        options={"max_sections": 10, "section_chars": 700},
                    ),
                )
                items = list(q_items) + list(a_items)
                serialized = serialize_context_items(items)
                gate_context = ContextBuildResult(
                    items=tuple(items),
                    serialized=serialized,
                    budget_chars=QUALITY_GATE_CONTEXT_POLICY.budget_chars,
                    char_count=len(serialized),
                    dropped_item_ids=("budget_degraded",),
                    missing_item_ids=(),
                )
            meta["context_quality_gate"] = gate_context.to_metadata(
                prompt_version=QUALITY_GATE_PROMPT.version
            )
            token = set_llm_node("quality_gate")
            try:
                answerability = await assess_answerability_with_llm(
                    model_router=self.model_router,
                    model_alias=self.model_alias,
                    query=str(state.get("query") or ""),
                    intent=intent,
                    report=report.model_dump() if report else None,
                    evidence=evidence,
                    calculations=calculations,
                    llm_unanswered=list(report.unanswered_aspects) if report else None,
                    coverage=completeness,
                    context_prompt=gate_context.serialized,
                )
            finally:
                reset_llm_node(token)
        else:
            answerability = assess_answerability(
                query=str(state.get("query") or ""),
                intent=intent,
                report=report.model_dump() if report else None,
                evidence=evidence,
                calculations=calculations,
                llm_unanswered=list(report.unanswered_aspects) if report else None,
                coverage=completeness,
            )

        meta["llm_called"] = answerability.source == "llm"
        meta["answerability_source"] = answerability.source
        meta["answerability_reason"] = answerability.reason
        missing_fields = list(completeness.get("missing_fields") or [])
        meta["missing_fields"] = missing_fields
        prev_missing = [
            f"{item.get('code')}:{item.get('ticker')}:{item.get('metric')}:{item.get('period')}"
            for item in (meta.get("previous_missing_fields") or [])
            if isinstance(item, dict)
        ]
        curr_missing = [
            f"{item.get('code')}:{item.get('ticker')}:{item.get('metric')}:{item.get('period')}"
            for item in missing_fields
            if isinstance(item, dict)
        ]
        no_progress = bool(
            replan_count > 0
            and curr_missing
            and set(curr_missing) == set(prev_missing)
        )
        meta["coverage_no_progress"] = no_progress

        # 仅实体失败或完全无证据时硬失败；缺计算走 answerability/replan
        hard_fail = bool(state.get("entity_error")) or (
            not evidence and replan_count >= 2
        )
        if hard_fail:
            decision = decide_quality_gate(
                verification,
                retry_count=retry_count,
                max_retries=0,
                force_fail=True,
                answerable=False,
                replan_count=replan_count,
            )
        else:
            decision = decide_quality_gate(
                verification,
                retry_count=retry_count,
                max_retries=self.max_retries,
                answerable=answerability.answered,
                replan_count=replan_count,
                max_replans=2,
                no_progress=no_progress,
            )
            # 无证据：最多 replan 1 次（换检索目标）；仍空则 degraded
            if not evidence and replan_count < 1:
                decision = decide_quality_gate(
                    verification,
                    retry_count=retry_count,
                    max_retries=0,
                    answerable=False,
                    replan_count=replan_count,
                    max_replans=1,
                )
            elif not evidence:
                decision = decide_quality_gate(
                    verification,
                    retry_count=retry_count,
                    max_retries=0,
                    force_fail=True,
                    answerable=False,
                    replan_count=replan_count,
                )

        # 存在 required 但无能力支持的需求：不得 complete success；纯 unsupported 不 replan
        if unsupported_missing:
            only_unsupported = all(
                isinstance(m, dict) and m.get("reason") == "no_capability_available"
                for m in (research_completeness.get("missing") or [])
            )
            if decision.action == "pass" or (
                only_unsupported and decision.action == "replan"
            ):
                from financial_agent.verification.quality_gate import GateDecision

                decision = GateDecision(
                    action="limited_answer",
                    retry_task_ids=[],
                    reason="no_capability_available",
                )

        soft_incomplete = bool(procedure_coverage.get("soft_incomplete"))
        critical_incomplete = bool(procedure_coverage.get("critical_incomplete"))
        must_gap_steps = list(procedure_coverage.get("must_incomplete_steps") or [])
        soft_gap_steps = list(procedure_coverage.get("soft_incomplete_steps") or [])
        meta["procedure_must_gaps"] = must_gap_steps
        meta["procedure_soft_gaps"] = soft_gap_steps

        # Must 缺口：仅当 LLM 也判定未回答时推动 replan；answered=true 不否决 pass
        # 无证据时空检索走 replan→failed，不被 blocked_only 抢成 limited_answer
        if critical_incomplete and evidence:
            from financial_agent.verification.quality_gate import GateDecision

            blocked_only = bool(procedure_coverage.get("blocked_steps")) and not bool(
                procedure_coverage.get("missing_requirements")
            )
            if blocked_only and decision.action in {"pass", "replan"}:
                decision = GateDecision(
                    action="limited_answer",
                    retry_task_ids=[],
                    reason="procedure_steps_blocked",
                )
            elif (
                not answerability.answered
                and decision.action == "pass"
            ):
                decision = GateDecision(
                    action="replan" if replan_count < 2 else "limited_answer",
                    retry_task_ids=[],
                    reason="procedure_incomplete",
                )
            # answered=true + pass：保留 pass，收尾以 degraded + limitations 标注缺口

        if decision.action == "replan":
            aspects = answerability.unanswered_aspects or focus or ["general"]
            if must_gap_steps:
                for sid in must_gap_steps[:6]:
                    tag = f"must_step:{sid}"
                    if tag not in aspects:
                        aspects.append(tag)
            meta["previous_missing_fields"] = missing_fields
            qual_goals: list[str] = []
            for item in list(meta.get("qualitative_gaps") or []) + missing_fields:
                if not isinstance(item, dict):
                    continue
                if str(item.get("code") or item.get("reason") or "") != (
                    "qualitative_topic_uncovered"
                ):
                    continue
                topic = str(item.get("topic") or item.get("metric") or "").strip()
                if not topic:
                    continue
                hints = {
                    "risk": "检索监管处罚、经营风险与合规披露",
                    "policy": "检索行业政策与监管变化",
                    "competition": "检索竞争格局、份额与主要对手",
                    "business_quality": "检索商业模式、护城河与业务概览",
                }
                qual_goals.append(hints.get(topic, f"补充定性主题检索：{topic}"))
            # Thesis Stress Test 验证问题 → 定向补证（不放宽 Gate）
            thesis_raw = state.get("research_thesis") or {}
            validation_qs = []
            if isinstance(thesis_raw, dict):
                validation_qs = [
                    str(q).strip()
                    for q in (thesis_raw.get("validation_questions") or [])
                    if str(q).strip()
                ]
            counter_raw = state.get("counter_check") or {}
            if isinstance(counter_raw, dict):
                validation_qs.extend(
                    str(q).strip()
                    for q in (counter_raw.get("suggested_retrieval_goals") or [])
                    if str(q).strip()
                )
            suggested = list(dict.fromkeys(
                qual_goals
                + validation_qs[:4]
                + list(answerability.suggested_retrieval_goals or [])
            ))
            replan_advice = {
                "reason": answerability.reason or decision.reason,
                "unanswered_aspects": list(aspects),
                "suggested_retrieval_goals": suggested,
                "priority_gaps": list(dict.fromkeys(list(aspects) + [
                    f"qual:{g}" for g in qual_goals[:4]
                ] + [f"validate:{q}" for q in validation_qs[:3]])),
            }
            # 保留 facts/evidence/calculations；清理 report/verification/final_answer
            # 对仍缺的 calc/valuation 任务置回 pending，强制重跑
            task_status = dict(state.get("task_status") or {})
            plan_raw = state.get("plan") or {}
            for task in plan_raw.get("tasks") or []:
                if not isinstance(task, dict):
                    continue
                ttype = str(task.get("type") or "")
                tid = str(task.get("id") or "")
                if not tid:
                    continue
                if ttype in {"calculation", "financial_analysis", "valuation"}:
                    # must 缺口或未回答焦点涉及估值/盈利时重跑
                    if must_gap_steps or any(
                        a in {"valuation", "profitability", "growth", "peer_comparison"}
                        or str(a).startswith("must_step:")
                        for a in aspects
                    ):
                        task_status[tid] = TaskStatus.PENDING.value
            return {
                "gate_action": "replan",
                "replan_count": replan_count + 1,
                "unanswered_aspects": aspects,
                "replan_advice": replan_advice,
                "task_status": task_status,
                "warnings": list(state.get("warnings") or [])
                + [
                    f"quality_gate_replan:{decision.reason}:{','.join(aspects)}",
                    *answerability.suggested_retrieval_goals[:3],
                ],
                "report": None,
                "verification": None,
                "final_answer": None,
                "analysis_signals": [],
                "scenarios": [],
                "signal_limitations": [],
                "evidence_annotations": [],
                "research_drivers": [],
                "research_thesis": None,
                "counter_check": None,
                "metadata": meta,
            }

        if decision.action == "retry":
            task_status = dict(state.get("task_status") or {})
            plan = ResearchPlan.model_validate(
                state.get("plan") or {"entity": "", "tasks": []}
            )
            reset = set(decision.retry_task_ids)
            changed = True
            while changed:
                changed = False
                for task in plan.tasks:
                    if task.id in reset:
                        continue
                    if any(dep in reset for dep in task.depends):
                        reset.add(task.id)
                        changed = True
            for tid in reset:
                task_status[tid] = TaskStatus.PENDING.value
            # 保留 Evidence；仅清理失败任务相关 calc/claim（简化：清 calc，保留证据）
            return {
                "gate_action": "retry",
                "retry_count": retry_count + 1,
                "task_status": task_status,
                "calculations": [],
                "claims": [
                    c
                    for c in (state.get("claims") or [])
                    if c.get("claim_type") != "numeric"
                ],
                "warnings": list(state.get("warnings") or [])
                + [f"quality_gate_retry:{decision.reason}"],
                "metadata": meta,
            }

        limited = decision.action in {"limited_answer", "failed"}
        final = (
            render_final_answer(report, limited=limited)
            if report
            else "无法生成报告：缺少结构化结果。"
        )
        # unanswered：仅保留 answerability 缺口；Gate 已回答时不合并 report 自拟缺口
        unanswered = list(answerability.unanswered_aspects)
        report_extra_gaps: list[str] = []
        if report and report.unanswered_aspects:
            for item in report.unanswered_aspects:
                text = str(item).strip()
                if not text:
                    continue
                if answerability.answered:
                    report_extra_gaps.append(text)
                elif text not in unanswered:
                    unanswered.append(text)
        # missing_fields / must_step 标签：不进用户可见 unanswered，进 limitations
        field_lim_notes: list[str] = []
        if not answerability.answered:
            for item in missing_fields[:12]:
                if not isinstance(item, dict):
                    continue
                code = str(item.get("code") or "")
                metric = str(item.get("metric") or "")
                if code == "missing_source" and not metric:
                    continue
                label = ".".join(
                    str(part)
                    for part in (
                        item.get("ticker") or item.get("entity") or "",
                        item.get("metric") or "",
                        item.get("period") or "",
                        item.get("code") or "",
                    )
                    if part
                )
                if label:
                    field_lim_notes.append(f"数据缺口：{label}")

        # gate_action = 循环决策；run_status = 交付质量（不因 should 缺口单独否决 completed）
        if state.get("entity_error"):
            run_status = "failed"
            node_status["quality_gate"] = "failed"
            gate_action = "failed"
        elif decision.action == "failed" and not verification.passed:
            run_status = "degraded"
            node_status["quality_gate"] = "failed"
            gate_action = "failed"
        elif decision.action == "limited_answer":
            run_status = "degraded"
            node_status["quality_gate"] = "degraded"
            gate_action = "limited_answer"
        elif not evidence or (require_calc and not calculations):
            run_status = "degraded"
            if decision.action == "failed":
                gate_action = "failed"
                node_status["quality_gate"] = "failed"
            else:
                node_status["quality_gate"] = "degraded"
                gate_action = (
                    "pass" if decision.action == "pass" else decision.action
                )
        elif not answerability.answered:
            run_status = "degraded"
            node_status["quality_gate"] = "degraded"
            gate_action = (
                "limited_answer" if decision.action == "limited_answer" else decision.action
            )
        elif critical_incomplete and decision.action == "pass":
            # must 未完成：可交付但 degraded；gate 保持 pass（循环已结束）
            run_status = "degraded"
            node_status["quality_gate"] = "degraded"
            gate_action = "pass"
        elif decision.action == "pass":
            run_status = "completed"
            node_status["quality_gate"] = "done"
            gate_action = "pass"
        else:
            run_status = "degraded"
            node_status["quality_gate"] = "degraded"
            gate_action = decision.action
            if not verification.passed:
                node_status["quality_gate"] = "failed"

        report_out = report.model_dump() if report else None
        if report_out is not None:
            report_out["unanswered_aspects"] = unanswered if not answerability.answered else []
            lims = list(report_out.get("limitations") or [])
            for sid in must_gap_steps:
                note = f"未完成必要步骤（must）：{sid}"
                if note not in lims:
                    lims.append(note)
            for sid in soft_gap_steps:
                note = f"未完成建议步骤（should）：{sid}"
                if note not in lims:
                    lims.append(note)
            for note in report_extra_gaps:
                tagged = f"报告提示缺口：{note}"
                if tagged not in lims:
                    lims.append(tagged)
            for note in field_lim_notes:
                if note not in lims:
                    lims.append(note)
            report_out["limitations"] = lims
            # 仅 must 缺口时把 report.status 标 degraded；should 只写 limitations
            if must_gap_steps and report_out.get("status") in {"completed", "complete"}:
                report_out["status"] = "degraded"

        return {
            "gate_action": gate_action,
            "final_answer": final,
            "output": final,
            "run_status": run_status,
            "unanswered_aspects": unanswered,
            "report": report_out,
            "node_domain_status": node_status,
            "metadata": meta,
        }

    async def save_memory(self, state: FinancialAgentState) -> dict[str, Any]:
        from financial_agent.context.context_builder import load_memory_context

        entity = (state.get("entity") or {}).get("name")
        period = (state.get("plan") or {}).get("period")
        task_ids = list((state.get("task_status") or {}).keys())
        self.memory.save_research_context(
            entity=entity,
            period=period,
            task_ids=task_ids,
            plan_summary=f"{entity}:{period}",
        )
        ctx = dict(state.get("context") or {})
        ctx["memory_context"] = load_memory_context(self.memory)
        meta = dict(state.get("metadata") or {})
        meta["llm_called"] = False
        return {
            "context": ctx,
            "metadata": meta,
        }


def route_after_resolve(state: FinancialAgentState) -> str:
    # 直答优先；研究路径下 entity_error/failed 仍走 finalize 收口
    if state.get("needs_research") is False:
        return "finalize_direct_answer"
    if state.get("entity_error") or state.get("run_status") == "failed":
        return "finalize_direct_answer"
    return "select_ready_tasks"


def route_after_select(state: FinancialAgentState) -> str:
    if state.get("entity_error") or state.get("run_status") == "failed":
        return "annotate_evidence"
    if state.get("current_task_id"):
        return "execute_task"
    return "annotate_evidence"


def route_after_merge(state: FinancialAgentState) -> str:
    plan = state.get("plan") or {}
    tasks = plan.get("tasks") or []
    status = state.get("task_status") or {}
    if not tasks:
        return "annotate_evidence"
    succeeded = {
        t["id"] for t in tasks if status.get(t["id"]) == TaskStatus.SUCCEEDED.value
    }
    blocked = {
        t["id"]
        for t in tasks
        if status.get(t["id"])
        in {
            TaskStatus.FAILED.value,
            TaskStatus.SKIPPED.value,
            TaskStatus.BLOCKED.value,
        }
    }
    for task in tasks:
        st = status.get(task["id"], TaskStatus.PENDING.value)
        if st != TaskStatus.PENDING.value:
            continue
        deps = task.get("depends") or []
        if any(dep in blocked for dep in deps):
            continue
        if all(dep in succeeded for dep in deps):
            return "select_ready_tasks"
    return "annotate_evidence"


def route_after_gate(state: FinancialAgentState) -> str:
    action = state.get("gate_action")
    if action == "retry":
        return "select_ready_tasks"
    if action == "replan":
        return "resolve_intent_entity"
    return "save_memory"
