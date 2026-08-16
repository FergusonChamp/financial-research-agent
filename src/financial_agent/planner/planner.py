"""结构化 Planner：问题驱动任务规划 + LLM Structured Output + 规则 fallback。"""

from __future__ import annotations

import json
import re
from typing import Any

from financial_agent.context.context_builder import (
    annotate_task_fields,
    build_tool_context,
    requirements_from_focus,
)
from financial_agent.context.contracts import ContextBuildResult, ContextSource
from financial_agent.context.engine import (
    ContextBuilderEngine,
    create_default_context_engine,
)
from financial_agent.context.node_policies import (
    INTENT_PLANNER_CONTEXT_POLICY,
    PLANNER_CONTEXT_POLICY,
)
from financial_agent.evidence.schemas import (
    DateRange,
    EntityRef,
    MemorySummary,
    ResearchIntent,
    ResearchPlan,
    ResearchRequirement,
    ResearchTask,
    TaskType,
)
from financial_agent.executor.capabilities import (
    DEFAULT_FINANCIAL_METRICS,
    DEFAULT_VALUATION_METRICS,
    normalize_metrics,
)
from financial_agent.planner.intent import (
    build_research_requirement,
    infer_focus_areas,
    is_comparison_query,
)
from financial_agent.planner.intent_solution import (
    extract_json_object,
    normalize_intent_solution,
    rule_intent_solution,
)
from financial_agent.planner.validator import validate_plan
from financial_agent.prompts import INTENT_PLANNER_PROMPT, PLANNER_PROMPT

_TASK_TYPE_FROM_CAP: dict[str, TaskType] = {
    "retrieval": TaskType.RETRIEVAL,
    "research": TaskType.RESEARCH,
    "calculation": TaskType.CALCULATION,
    "financial_analysis": TaskType.FINANCIAL_ANALYSIS,
    "valuation": TaskType.VALUATION,
    "analysis": TaskType.ANALYSIS,
}


def _normalize_plan_payload(data: dict[str, Any]) -> dict[str, Any]:
    """规范化 LLM JSON，降低 Pydantic 校验失败率。"""
    period = data.get("period")
    if isinstance(period, dict):
        data["period"] = (
            period.get("label")
            or f"{period.get('start')}-{period.get('end')}"
        )
    tasks = data.get("tasks") or []
    for task in tasks:
        if not isinstance(task, dict):
            continue
        cc = task.get("completion_criteria")
        if isinstance(cc, dict):
            task["completion_criteria"] = [f"{k}:{v}" for k, v in cc.items()]
        elif cc is not None and not isinstance(cc, list):
            task["completion_criteria"] = [str(cc)]
        ttype = str(task.get("type") or "retrieval")
        if ttype in {"calculation", "financial_analysis", "valuation"}:
            fb = (
                DEFAULT_VALUATION_METRICS
                if ttype == "valuation"
                else DEFAULT_FINANCIAL_METRICS
            )
            normalized, _ = normalize_metrics(
                list(task.get("metrics") or []),
                task_type=ttype,
                fallback=fb,
            )
            task["metrics"] = normalized
        # analysis 不得带估值类工具误导
        if ttype == "analysis":
            task["metrics"] = []
            tools = [t for t in (task.get("required_tools") or []) if t != "financial_calculator"]
            task["required_tools"] = tools
        # 兼容 task_id / objective / dependencies
        if task.get("task_id") and not task.get("id"):
            task["id"] = task["task_id"]
        if task.get("objective") and not task.get("goal"):
            task["goal"] = task["objective"]
        if task.get("dependencies") and not task.get("depends"):
            task["depends"] = list(task["dependencies"])
    data["tasks"] = [annotate_task_fields(t) for t in tasks if isinstance(t, dict)]
    return data


def _extract_json(text: str) -> dict[str, Any]:
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        raise ValueError("模型输出中未找到 JSON 对象")
    data = json.loads(m.group(0))
    if not isinstance(data, dict):
        raise ValueError("JSON 根节点必须是 object")
    return data


class StructuredPlanner:
    """LLM Structured Planner；失败回退问题驱动规则模板。"""

    def __init__(
        self,
        *,
        model_router: Any | None = None,
        model_alias: str = "chat.default",
        max_tasks: int = 12,
        tool_whitelist: set[str] | None = None,
        context_engine: ContextBuilderEngine | None = None,
        context_assembler: ContextBuilderEngine | None = None,
    ) -> None:
        self.model_router = model_router
        self.model_alias = model_alias
        self.max_tasks = max_tasks
        self.tool_whitelist = tool_whitelist
        self.context_engine = (
            context_engine or context_assembler or create_default_context_engine()
        )
        self.last_llm_called = False
        self.last_context_result: ContextBuildResult | None = None
        self.last_intent_context_result: ContextBuildResult | None = None

    def _finalize_plan(self, plan: ResearchPlan) -> ResearchPlan:
        """补齐 Phase1 task 扩展字段，并强制任务预算裁剪。"""
        finalized: list[ResearchTask] = []
        for task in plan.tasks:
            data = annotate_task_fields(task.model_dump())
            finalized.append(ResearchTask.model_validate(data))
        plan.tasks = finalized
        # 定性一 topic 一任务后步骤数膨胀，统一在收口处 truncate
        return validate_plan(
            plan,
            max_tasks=self.max_tasks,
            tool_whitelist=self.tool_whitelist,
            on_overflow="truncate",
        )

    def resolve_entity(self, query: str) -> EntityRef:
        """模板路径占位；生产实体解析由 CompanyResolverTool / AshareEntityProvider 负责。"""
        m_code = re.search(r"(?<!\d)(\d{6})(?!\d)", query or "")
        if m_code:
            return EntityRef(name=m_code.group(1), ticker=m_code.group(1), aliases=[m_code.group(1)])
        m = re.search(r"分析(.{2,12}?)(?:的|未来|最近|投资|成长|$)", query or "")
        name = m.group(1).strip() if m else ""
        if not name:
            raise ValueError("无法从查询解析公司实体；请使用 company_resolver")
        return EntityRef(name=name, ticker=None, aliases=[name])

    def resolve_period(self, query: str) -> DateRange:
        m = re.search(r"(20\d{2})\s*[-—~至到]\s*(20\d{2})", query)
        if m:
            return DateRange(
                start=m.group(1), end=m.group(2), label=f"{m.group(1)}-{m.group(2)}"
            )
        if "三年" in query or "最近三年" in query:
            return DateRange(start="2022", end="2024", label="2022-2024")
        if "未来" in query:
            return DateRange(start="2021", end="2024", label="2021-2024")
        return DateRange(start="2021", end="2024", label="2021-2024")

    def resolve_intent(
        self,
        query: str,
        *,
        compare_entities: list[EntityRef] | None = None,
    ) -> ResearchIntent:
        focus = infer_focus_areas(query)
        peers = list(compare_entities or [])
        kind = "single_company_research"
        if peers and (is_comparison_query(query) or "peer_comparison" in focus):
            kind = "peer_comparison"
            if "peer_comparison" not in focus:
                focus = [*focus, "peer_comparison"]
        return ResearchIntent(
            kind=kind,
            goal=query,
            focus_areas=focus,
            compare_entities=peers,
        )

    def _preferred_metrics(self, memory: MemorySummary | None) -> list[str]:
        if not memory:
            return ["revenue_growth", "cagr", "margin"]
        preferred = list(memory.preferred_metrics or [])
        fin = [m for m in preferred if m in {"revenue_growth", "cagr", "margin"}]
        if not fin:
            prefs = " ".join(memory.preferences or [])
            if "成长" in prefs:
                fin.extend(["revenue_growth", "cagr"])
            if "盈利" in prefs or "margin" in prefs.lower():
                fin.append("margin")
        if not fin:
            fin = ["revenue_growth", "cagr", "margin"]
        seen: set[str] = set()
        out: list[str] = []
        for m in fin:
            if m not in seen:
                seen.add(m)
                out.append(m)
        return out

    def _valuation_metrics(self, memory: MemorySummary | None) -> list[str]:
        if not memory:
            return ["pe", "pb"]
        preferred = [m for m in (memory.preferred_metrics or []) if m in {"pe", "pb"}]
        prefs = " ".join(memory.preferences or [])
        if "估值" in prefs:
            preferred = ["pe", "pb"]
        return preferred or ["pe", "pb"]

    async def resolve_intent_solution(
        self,
        *,
        query: str,
        state: dict[str, Any] | None = None,
        entity: EntityRef | None = None,
        period: DateRange | None = None,
    ) -> dict[str, Any]:
        """LLM 产出 Intent Solution JSON；失败回退规则。"""
        self.last_intent_context_result = None
        state_payload = dict(state or {})
        state_payload.setdefault("query", query)
        peers = self._compare_entities_from_state(state_payload, entity) if entity else []
        if entity is not None:
            state_payload.setdefault("entity", entity.model_dump())
        if period is not None:
            state_payload.setdefault("analysis_period", period.model_dump())
        if self.model_router is None:
            return rule_intent_solution(query, compare_entities=peers)
        tools = sorted(self.tool_whitelist or [])
        tool_context = build_tool_context(tools)
        capabilities = list(tool_context.get("tools") or [])
        try:
            context_result = self.context_engine.build(
                INTENT_PLANNER_CONTEXT_POLICY,
                ContextSource(
                    state=state_payload,
                    memory=(state_payload.get("context") or {}).get("memory_context")
                    or {},
                    capabilities=capabilities,
                ),
            )
            self.last_intent_context_result = context_result
            messages = INTENT_PLANNER_PROMPT.messages(context_result)
            result = await self.model_router.achat(self.model_alias, messages)
            content = ""
            if hasattr(result, "message") and result.message is not None:
                content = result.message.content or ""
            elif isinstance(result, dict):
                content = str(result.get("content") or result.get("text") or "")
            else:
                content = str(result)
            raw = extract_json_object(content)
            return normalize_intent_solution(
                raw, query=query, compare_entities=peers
            )
        except Exception:  # noqa: BLE001
            return rule_intent_solution(query, compare_entities=peers)

    def compile_solution_to_plan(
        self,
        *,
        query: str,
        entity: EntityRef,
        period: DateRange,
        intent_solution: dict[str, Any],
        compare_entities: list[EntityRef] | None = None,
        memory: MemorySummary | None = None,
        state: dict[str, Any] | None = None,
    ) -> ResearchPlan:
        """将 Intent Solution 确定性编译为 Framework→Procedure→Tasks。"""
        from financial_agent.research.framework import build_research_framework
        from financial_agent.research.requirements import framework_to_requirements

        solution = normalize_intent_solution(
            intent_solution, query=query, compare_entities=compare_entities
        )
        peers = list(compare_entities or [])
        focus = list(solution.get("focus_areas") or [])
        qtype = str(solution.get("question_type") or "")
        framework = build_research_framework(
            query=query,
            entities=[entity],
            compare_entities=peers,
            period=period,
            focus_areas=focus,
            question_type=qtype or None,
        )
        schema = framework_to_requirements(framework)
        requirement = build_research_requirement(
            query=query,
            entities=[entity],
            compare_entities=peers,
            period=period,
            focus_areas=focus,
        )
        plan = self.build_capability_driven_plan(
            query=query,
            entity=entity,
            period=period,
            requirement=requirement,
            requirement_schema=schema.model_dump(),
            research_framework=framework.model_dump(),
            focus_areas=focus,
            compare_entities=peers,
        )
        # 将 suggested_tasks / replan_advice goals 写入 gap task 润色线索
        state_payload = dict(state or {})
        unanswered = list(state_payload.get("unanswered_aspects") or [])
        replan_count = int(state_payload.get("replan_count") or 0)
        advice = state_payload.get("replan_advice") or {}
        goals = [
            str(g)
            for g in (advice.get("suggested_retrieval_goals") or [])
            if str(g).strip()
        ]
        for item in solution.get("suggested_tasks") or []:
            if isinstance(item, dict) and item.get("goal"):
                goals.append(str(item["goal"]))
        if unanswered and replan_count > 0:
            existing_raw = state_payload.get("plan")
            existing = (
                ResearchPlan.model_validate(existing_raw) if existing_raw else plan
            )
            missing_fields = list(
                (state_payload.get("metadata") or {}).get("missing_fields")
                or (state_payload.get("metadata") or {})
                .get("evidence_completeness", {})
                .get("missing_fields")
                or []
            )
            try:
                plan = self.build_gap_plan(
                    query=query,
                    entity=entity,
                    period=period,
                    unanswered_aspects=unanswered
                    or list(advice.get("unanswered_aspects") or [])
                    or list(solution.get("priority_gaps") or []),
                    existing=existing,
                    replan_index=replan_count,
                    missing_fields=missing_fields,
                    research_procedure=plan.research_procedure,
                    task_status=dict(state_payload.get("task_status") or {}),
                )
            except Exception:  # noqa: BLE001
                pass
            if goals:
                plan = self._apply_replan_goal_hints(plan, goals)
        if memory is not None:
            _ = memory
        return self._finalize_plan(plan)

    def _apply_replan_goal_hints(
        self, plan: ResearchPlan, goals: list[str]
    ) -> ResearchPlan:
        """把 Gate/Intent 建议写入新增 gap_* task 的 goal（不改结构）。"""
        if not goals:
            return plan
        hint_iter = list(goals)
        idx = 0
        updated: list[ResearchTask] = []
        for task in plan.tasks:
            tid = str(task.id or "")
            if tid.startswith("gap_") and idx < len(hint_iter):
                hint = hint_iter[idx]
                idx += 1
                goal = f"{task.goal}；补充目标：{hint}" if task.goal else hint
                updated.append(task.model_copy(update={"goal": goal, "objective": goal}))
            else:
                updated.append(task)
        return plan.model_copy(update={"tasks": updated})

    def _ensure_capability_plan(
        self,
        *,
        query: str,
        entity: EntityRef,
        period: DateRange,
        focus_areas: list[str] | None = None,
        compare_entities: list[EntityRef] | None = None,
        requirement_schema: dict[str, Any] | None = None,
        research_framework: dict[str, Any] | None = None,
        capability_plan: dict[str, Any] | None = None,
    ) -> tuple[Any, Any]:
        """确保 CapabilityPlan + 注解后的 RequirementSchema 就绪。"""
        from financial_agent.research.capabilities import resolve_capability_plan
        from financial_agent.research.capabilities.schema import CapabilityPlan
        from financial_agent.research.framework import build_research_framework
        from financial_agent.research.requirements import (
            RequirementSchema,
            framework_to_requirements,
        )

        schema_raw = dict(requirement_schema or {})
        if not schema_raw:
            fw = dict(research_framework or {})
            if not fw:
                fw = build_research_framework(
                    query=query,
                    entities=[entity],
                    compare_entities=list(compare_entities or []),
                    period=period,
                    focus_areas=list(focus_areas or infer_focus_areas(query)),
                ).model_dump()
            schema_raw = framework_to_requirements(fw).model_dump()
        if capability_plan:
            plan = CapabilityPlan.model_validate(capability_plan)
            schema = RequirementSchema.model_validate(schema_raw)
            # 若 schema 尚未注解，再 resolve 一次以对齐 status
            if not any(i.capability_id or i.status != "pending" for i in schema.requirements):
                plan, schema = resolve_capability_plan(schema)
            return plan, schema
        return resolve_capability_plan(schema_raw)

    def build_capability_driven_plan(
        self,
        *,
        query: str,
        entity: EntityRef,
        period: DateRange,
        requirement: ResearchRequirement | None = None,
        requirement_schema: dict[str, Any] | None = None,
        research_framework: dict[str, Any] | None = None,
        capability_plan: dict[str, Any] | None = None,
        research_procedure: dict[str, Any] | None = None,
        focus_areas: list[str] | None = None,
        compare_entities: list[EntityRef] | None = None,
    ) -> ResearchPlan:
        """CapabilityPlan → ResearchProcedure → Tasks 主路径。"""
        from financial_agent.research.capabilities import tasks_from_capability_plan
        from financial_agent.research.procedure import (
            build_research_procedure,
            tasks_from_procedure,
        )

        peers = list(compare_entities or [])
        cap_plan, schema = self._ensure_capability_plan(
            query=query,
            entity=entity,
            period=period,
            focus_areas=focus_areas,
            compare_entities=peers,
            requirement_schema=requirement_schema,
            research_framework=research_framework,
            capability_plan=capability_plan,
        )
        fw = dict(research_framework or {})
        if research_procedure:
            from financial_agent.research.procedure.schema import ResearchProcedure

            procedure = ResearchProcedure.model_validate(research_procedure)
        else:
            procedure = build_research_procedure(
                fw,
                schema,
                cap_plan,
                focus_areas=focus_areas,
                compare_entities=peers,
            )
        try:
            tasks = tasks_from_procedure(
                procedure,
                entity=entity,
                period=period,
                compare_entities=peers,
            )
        except Exception:  # noqa: BLE001
            # 无模板/构建失败时兜底旧 capability→tasks
            tasks = tasks_from_capability_plan(
                cap_plan,
                entity=entity,
                period=period,
                schema=schema,
                compare_entities=peers,
            )
        if not tasks:
            tasks = tasks_from_capability_plan(
                cap_plan,
                entity=entity,
                period=period,
                schema=schema,
                compare_entities=peers,
            )
        # 与旧默认计划一致：用户明确跳过估值时剔除估值步骤
        q = query or ""
        if "只要财务" in q or "跳过估值" in q:
            tasks = [
                t
                for t in tasks
                if t.capability_id != "valuation_snapshot"
                and t.type.value != "valuation"
                and t.procedure_step_id != "valuation"
            ]
        period_label = period.label or f"{period.start}-{period.end}"
        info = [
            f"capability_coverage:{cap_plan.coverage_score}",
            f"procedure_steps:{len(procedure.steps)}",
            *[f"blocked:{rid}" for rid in cap_plan.blocked_requirements[:12]],
        ]
        return ResearchPlan(
            entity=entity.name,
            ticker=entity.ticker,
            period=period_label,
            analysis_period=period,
            compare_entities=peers,
            requirement=requirement,
            required_information=info,
            tasks=tasks,
            execution_order=[t.id for t in tasks],
            capability_plan=cap_plan.model_dump(),
            research_procedure=procedure.model_dump(),
        )

    def _apply_llm_polish(
        self, base: ResearchPlan, llm_plan: ResearchPlan
    ) -> ResearchPlan:
        """LLM 仅可润色 goal；结构字段一律以 polish 前 base task 为准。"""
        from financial_agent.research.capabilities import get_default_registry

        known = get_default_registry().ids()
        goal_by_step: dict[str, str] = {}
        goal_by_cap: dict[str, str] = {}
        for task in llm_plan.tasks:
            if task.goal and task.procedure_step_id:
                goal_by_step[task.procedure_step_id] = task.goal
            if task.capability_id and task.capability_id in known and task.goal:
                goal_by_cap[task.capability_id] = task.goal
        polished: list[ResearchTask] = []
        for task in base.tasks:
            new_goal = None
            if task.procedure_step_id and task.procedure_step_id in goal_by_step:
                new_goal = goal_by_step[task.procedure_step_id]
            elif task.capability_id and task.capability_id in goal_by_cap:
                new_goal = goal_by_cap[task.capability_id]
            if new_goal:
                # Before polish: ResearchTask = authoritative structure
                # After polish: only goal changes
                polished.append(
                    task.model_copy(
                        update={
                            "goal": new_goal,
                            "method": task.method,
                            "depends": list(task.depends),
                            "capability_id": task.capability_id,
                            "requirement_ids": list(task.requirement_ids),
                            "procedure_step_id": task.procedure_step_id,
                            "executor": task.executor,
                        }
                    )
                )
            else:
                polished.append(task)
        return base.model_copy(
            update={
                "tasks": polished,
                "execution_order": [t.id for t in polished],
                "research_procedure": dict(base.research_procedure or {}),
                "capability_plan": dict(base.capability_plan or {}),
            }
        )

    def build_default_plan(
        self,
        *,
        query: str,
        entity: EntityRef,
        period: DateRange,
        memory: MemorySummary | None = None,
        focus_areas: list[str] | None = None,
        compare_entities: list[EntityRef] | None = None,
        requirement: ResearchRequirement | None = None,
        requirement_schema: dict[str, Any] | None = None,
        research_framework: dict[str, Any] | None = None,
        capability_plan: dict[str, Any] | None = None,
        prefer_capability: bool = True,
    ) -> ResearchPlan:
        """按用户问题焦点组装任务；有 RequirementSchema 时走 Capability 主路径。"""
        if prefer_capability and (
            requirement_schema or capability_plan or research_framework
        ):
            try:
                plan = self.build_capability_driven_plan(
                    query=query,
                    entity=entity,
                    period=period,
                    requirement=requirement,
                    requirement_schema=requirement_schema,
                    research_framework=research_framework,
                    capability_plan=capability_plan,
                    focus_areas=focus_areas,
                    compare_entities=compare_entities,
                )
                if plan.tasks:
                    return plan
            except Exception:  # noqa: BLE001
                pass

        company = entity.name
        ticker = entity.ticker
        period_label = period.label or f"{period.start}-{period.end}"
        focus = list(focus_areas or infer_focus_areas(query))
        peers = [
            e
            for e in (compare_entities or [])
            if e.ticker and e.ticker != ticker and e.name
        ][:2]
        need_compare = bool(peers) and (
            "peer_comparison" in focus or is_comparison_query(query)
        )
        if need_compare and "peer_comparison" not in focus:
            focus = [*focus, "peer_comparison"]
        filters = {
            "company": company,
            "ticker": ticker,
            "period": period_label,
            "document_type": ["annual_report", "announcement"],
        }
        fin_metrics = self._preferred_metrics(memory)
        val_metrics = self._valuation_metrics(memory)
        tasks: list[ResearchTask] = []

        # research_requirements 强化财务/估值开窗
        req = requirements_from_focus(focus, query=query)
        need_financial_docs = bool(
            {"financials", "growth", "profitability", "valuation", "peer_comparison"}
            & set(focus)
        ) or req.need_financial_statement or not focus
        need_calc = bool(
            {"financials", "growth", "profitability", "peer_comparison"} & set(focus)
        ) or req.need_financial_statement
        need_valuation = (
            ("valuation" in focus or req.need_valuation) and not need_compare
        )
        need_competition = "competition" in focus
        need_bq = "business_quality" in focus
        need_risk = "risk" in focus

        # 估值依赖财务证据与指标计算
        if need_valuation:
            need_financial_docs = True
            need_calc = True

        intent_bits = (query or "") + " " + " ".join((memory.preferences if memory else []) or [])
        skip_valuation = "只要财务" in intent_bits or "跳过估值" in intent_bits
        if skip_valuation:
            need_valuation = False
            need_financial_docs = True
            need_calc = True

        if need_competition:
            tasks.append(
                ResearchTask(
                    id="competition_research",
                    type=TaskType.RETRIEVAL,
                    goal=f"检索{company}行业竞争格局、市占率与主要对手比较，回答用户关于竞争的问题",
                    depends=[],
                    required_tools=["financial_retrieval"],
                    retrieval_filters={
                        **filters,
                        "document_type": ["announcement", "research", "annual_report"],
                        "topic": "competition",
                    },
                    completion_criteria=["至少一条竞争相关 Evidence"],
                )
            )

        if need_bq:
            tasks.append(
                ResearchTask(
                    id="business_quality_research",
                    type=TaskType.RETRIEVAL,
                    goal=f"检索{company}经营质量、业务结构与核心竞争力材料",
                    depends=[],
                    required_tools=["financial_retrieval"],
                    retrieval_filters={
                        **filters,
                        "topic": "business_quality",
                    },
                    completion_criteria=["至少一条经营质量相关 Evidence"],
                )
            )

        if need_risk and not need_financial_docs:
            tasks.append(
                ResearchTask(
                    id="risk_research",
                    type=TaskType.RETRIEVAL,
                    goal=f"检索{company}主要风险因素与不利披露",
                    depends=[],
                    required_tools=["financial_retrieval"],
                    retrieval_filters={**filters, "topic": "risk"},
                    completion_criteria=["至少一条风险相关 Evidence"],
                )
            )

        if need_financial_docs:
            tasks.append(
                ResearchTask(
                    id="financial_report",
                    type=TaskType.RETRIEVAL,
                    goal=f"获取{company}指定期间年报/公告与财务摘要，支撑回答：{query[:80]}",
                    depends=[],
                    required_tools=["financial_retrieval"],
                    retrieval_filters=filters,
                    completion_criteria=["至少一条相关 Evidence"],
                )
            )

        peer_retrieval_ids: list[str] = []
        if need_compare:
            for peer in peers:
                tid = f"financial_report_{peer.ticker}"
                peer_retrieval_ids.append(tid)
                tasks.append(
                    ResearchTask(
                        id=tid,
                        type=TaskType.RETRIEVAL,
                        goal=(
                            f"获取对比公司{peer.name}（{peer.ticker}）指定期间财务摘要，"
                            f"支撑与{company}的横向比较"
                        ),
                        depends=[],
                        required_tools=["financial_retrieval"],
                        retrieval_filters={
                            "company": peer.name,
                            "ticker": peer.ticker,
                            "period": period_label,
                            "document_type": ["annual_report", "announcement"],
                            "topic": "peer_compare",
                        },
                        completion_criteria=[f"至少一条{peer.name}相关 Evidence"],
                    )
                )

        # 若只有定性任务且无财务检索，保底一条通用检索
        if not tasks:
            tasks.append(
                ResearchTask(
                    id="topic_research",
                    type=TaskType.RETRIEVAL,
                    goal=f"围绕用户问题检索{company}相关材料：{query[:100]}",
                    depends=[],
                    required_tools=["financial_retrieval"],
                    retrieval_filters=filters,
                    completion_criteria=["至少一条相关 Evidence"],
                )
            )

        retrieval_ids = [t.id for t in tasks if t.type == TaskType.RETRIEVAL]
        primary_retrieval = (
            "financial_report"
            if "financial_report" in retrieval_ids
            else retrieval_ids[0]
        )
        calc_depends = [primary_retrieval, *peer_retrieval_ids]

        if need_calc:
            calc_goal = (
                f"基于双方 Evidence 计算{company}与对比公司的盈利/增长指标并支撑差异分析"
                if need_compare
                else "基于 Evidence 计算财务/盈利/增长指标以回答用户问题"
            )
            tasks.append(
                ResearchTask(
                    id="financial_metrics",
                    type=TaskType.CALCULATION,
                    goal=calc_goal,
                    depends=calc_depends,
                    required_tools=["financial_calculator"],
                    metrics=fin_metrics,
                    completion_criteria=["产出 CalculationResult"],
                )
            )

        if need_valuation and not skip_valuation:
            val_deps = (
                ["financial_metrics"]
                if need_calc
                else [primary_retrieval]
            )
            tasks.append(
                ResearchTask(
                    id="valuation",
                    type=TaskType.VALUATION,
                    goal="基于 Evidence 执行 PE/PB 估值以回答投资价值问题",
                    depends=val_deps,
                    required_tools=["financial_calculator"],
                    metrics=val_metrics,
                    method="PE comparison",
                    completion_criteria=["产出估值 Calculation 与 Claim"],
                )
            )

        required_info = ["evidence"]
        if need_financial_docs:
            required_info.extend(["annual_report", "announcement"])
        if need_calc:
            required_info.append("financial_metrics")
        if need_valuation and not skip_valuation:
            required_info.append("valuation")
        if need_competition:
            required_info.append("competition")
        if need_bq:
            required_info.append("business_quality")
        if need_compare:
            required_info.append("peer_comparison")

        plan = ResearchPlan(
            entity=company,
            ticker=ticker,
            period=period_label,
            analysis_period=period,
            compare_entities=peers,
            requirement=requirement
            or build_research_requirement(
                query=query,
                entities=[entity],
                compare_entities=peers,
                period=period,
                focus_areas=focus,
            ),
            required_information=required_info,
            tasks=tasks,
        )
        plan = validate_plan(
            plan,
            max_tasks=self.max_tasks,
            tool_whitelist=self.tool_whitelist,
            on_overflow="truncate",
        )
        return self.ensure_focus_coverage(
            plan,
            query=query,
            entity=entity,
            period=period,
            focus_areas=focus,
            memory=memory,
            compare_entities=peers,
        )

    def build_gap_plan(
        self,
        *,
        query: str,
        entity: EntityRef,
        period: DateRange,
        unanswered_aspects: list[str],
        existing: ResearchPlan | None = None,
        replan_index: int = 1,
        missing_fields: list[dict[str, Any]] | None = None,
        research_procedure: dict[str, Any] | None = None,
        task_status: dict[str, str] | None = None,
    ) -> ResearchPlan:
        """针对未覆盖焦点/字段缺口追加最小检索/计算任务。"""
        company = entity.name
        ticker = entity.ticker
        period_label = period.label or f"{period.start}-{period.end}"
        existing_ids = {t.id for t in (existing.tasks if existing else [])}
        suffix = f"_r{replan_index}"
        filters = {
            "company": company,
            "ticker": ticker,
            "period": period_label,
            "document_type": ["annual_report", "announcement", "research"],
        }
        tasks: list[ResearchTask] = list(existing.tasks) if existing else []
        new_tasks: list[ResearchTask] = []

        # Procedure 优先：按 data/method/capability 缺口补洞，不重建整图
        proc_raw = dict(
            research_procedure
            or (existing.research_procedure if existing else {})
            or {}
        )
        if proc_raw and (missing_fields or task_status):
            from financial_agent.executor.capabilities import CAPABILITIES
            from financial_agent.research.capabilities import get_default_registry
            from financial_agent.research.procedure.execution_graph import (
                task_ids_for_step,
            )
            from financial_agent.research.procedure.gaps import (
                gap_task_id,
                resolve_procedure_gaps,
            )
            from financial_agent.research.procedure.schema import ResearchProcedure

            proc = ResearchProcedure.model_validate(proc_raw)
            reg = get_default_registry()
            by_id = {s.id: s for s in proc.steps}
            proc_gaps = resolve_procedure_gaps(
                proc,
                missing_fields=missing_fields,
                task_status=task_status,
            )
            touched_steps: set[str] = set()
            for gap in proc_gaps:
                if gap.gap_type == "capability":
                    continue
                target = by_id.get(gap.step_id)
                if target is None:
                    continue
                method = gap.method
                cap_id = gap.capability_id or target.capability_id
                if not cap_id:
                    continue
                gap_id = gap_task_id(target.id, method, replan_index)
                if gap_id in existing_ids or any(t.id == gap_id for t in new_tasks):
                    continue
                # 跨 step 依赖：依赖步全部 method task ids
                depends: list[str] = []
                for dep in target.depends_on:
                    dep_step = by_id.get(dep)
                    if dep_step is None:
                        continue
                    for dep_tid in task_ids_for_step(dep_step):
                        if any(t.id == dep_tid for t in tasks):
                            depends.append(dep_tid)
                # 同 step 内：method gap 依赖已成功的前置 method
                if method and len(target.research_methods or []) > 1:
                    pairs = list(
                        zip(
                            target.research_methods,
                            target.required_capabilities
                            or ([target.capability_id] if target.capability_id else []),
                        )
                    )
                    for m, _c in pairs:
                        if m == method:
                            break
                        prior = f"proc_{target.id}__{m}"
                        if any(t.id == prior for t in tasks):
                            depends.append(prior)
                cap = reg.get(cap_id)
                ttype = TaskType.RETRIEVAL
                if cap and cap.task_type in _TASK_TYPE_FROM_CAP:
                    ttype = _TASK_TYPE_FROM_CAP[cap.task_type]
                elif target.task_type == "calculation":
                    ttype = TaskType.CALCULATION
                elif target.task_type == "valuation":
                    ttype = TaskType.VALUATION
                elif target.task_type in {"research", "analysis"}:
                    ttype = (
                        TaskType.RESEARCH
                        if target.task_type == "research"
                        else TaskType.ANALYSIS
                    )
                tools = sorted(
                    (
                        CAPABILITIES.get(ttype).required_tools
                        if CAPABILITIES.get(ttype)
                        else []
                    )
                )
                metric = gap.metric
                criteria = list(target.completion_criteria or [])
                if not criteria:
                    criteria = [f"cover:{metric or target.id}"]
                gap_filters = {
                    **filters,
                    "procedure_step": target.id,
                    "research_method": method or "",
                    "required_metrics": [metric] if metric else [],
                    "gap_type": gap.gap_type,
                }
                goal = (
                    f"补洞步骤 {target.id}"
                    + (f"/{method}" if method else "")
                    + f": {gap.gap_type} {metric or gap.reason or '缺口'}"
                )
                # 定性缺口：强制 topic filter + 定向 goal
                if (
                    cap_id == "qualitative_topic_research"
                    or gap.reason == "qualitative_topic_uncovered"
                ):
                    topic_raw = str(metric or method or "risk").strip().lower()
                    topic_map = {
                        "policy": "risk",
                        "industry_change": "risk",
                        "industry": "business_quality",
                    }
                    topic = topic_map.get(topic_raw, topic_raw)
                    gap_filters["topic"] = topic
                    gap_filters["source_topic"] = topic_raw
                    hints = {
                        "risk": "监管处罚与经营风险",
                        "competition": "竞争格局与市场份额",
                        "business_quality": "商业模式与业务质量",
                    }
                    goal = (
                        f"补充定性检索以覆盖「{topic_raw}」"
                        f"（{hints.get(topic, topic)}）；问题：{query[:80]}"
                    )
                    criteria = list(criteria) + [f"topic_covered:{topic_raw}"]
                    ttype = TaskType.RESEARCH
                    tools = sorted(
                        (
                            CAPABILITIES.get(ttype).required_tools
                            if CAPABILITIES.get(ttype)
                            else tools
                        )
                    )
                new_tasks.append(
                    ResearchTask(
                        id=gap_id,
                        type=ttype,
                        goal=goal,
                        depends=depends,
                        required_tools=tools,
                        metrics=[metric]
                        if metric
                        else list(target.input_requirements)[:6],
                        retrieval_filters=gap_filters,
                        completion_criteria=criteria,
                        requirement_ids=list(target.requirement_ids),
                        capability_id=cap_id,
                        executor=cap.executor if cap else None,
                        method=method,
                        procedure_step_id=target.id,
                        produces=list(target.output_types),
                    )
                )
                touched_steps.add(target.id)
            if new_tasks:
                all_tasks = tasks + new_tasks
                return ResearchPlan(
                    entity=company,
                    ticker=ticker,
                    period=period_label,
                    analysis_period=period,
                    compare_entities=list(existing.compare_entities) if existing else [],
                    requirement=existing.requirement if existing else None,
                    required_information=list(existing.required_information or [])
                    + [f"gap_procedure_steps:{','.join(sorted(touched_steps))}"],
                    tasks=all_tasks,
                    execution_order=[t.id for t in all_tasks],
                    capability_plan=dict(existing.capability_plan or {})
                    if existing
                    else {},
                    research_procedure=proc.model_dump(),
                )

        # 字段级缺口：优先生成定向任务
        field_metrics: list[str] = []
        field_tickers: dict[str, str] = {}
        for item in missing_fields or []:
            if not isinstance(item, dict):
                continue
            metric = str(item.get("metric") or "").strip()
            if metric:
                field_metrics.append(metric)
            gap_ticker = str(item.get("ticker") or "").strip()
            gap_entity = str(item.get("entity") or "").strip()
            if gap_ticker:
                field_tickers[gap_ticker.zfill(6)] = gap_entity or gap_ticker
            code = str(item.get("code") or "")
            if code == "missing_peer" and gap_ticker:
                ptid = f"gap_peer_{gap_ticker}{suffix}"
                if ptid not in existing_ids and not any(t.id == ptid for t in new_tasks):
                    new_tasks.append(
                        ResearchTask(
                            id=ptid,
                            type=TaskType.RETRIEVAL,
                            goal=f"补充检索对比公司{gap_entity or gap_ticker}缺失字段",
                            depends=[],
                            required_tools=["financial_retrieval"],
                            retrieval_filters={
                                "company": gap_entity or gap_ticker,
                                "ticker": gap_ticker.zfill(6),
                                "period": period_label,
                                "document_type": ["annual_report", "announcement"],
                                "topic": "peer_compare",
                                "required_metrics": [metric] if metric else [],
                            },
                            completion_criteria=[
                                f"覆盖 {gap_ticker}.{metric or '*'}.{item.get('period') or '*'}"
                            ],
                        )
                    )
        if field_metrics:
            ret_id = f"gap_fields_docs{suffix}"
            calc_id = f"gap_fields_metrics{suffix}"
            if ret_id not in existing_ids and not any(t.id == ret_id for t in new_tasks):
                new_tasks.append(
                    ResearchTask(
                        id=ret_id,
                        type=TaskType.RETRIEVAL,
                        goal=(
                            "按缺失字段补充财务材料："
                            + ",".join(sorted(set(field_metrics))[:8])
                        ),
                        depends=[],
                        required_tools=["financial_retrieval"],
                        retrieval_filters={
                            **filters,
                            "topic": "financials",
                            "required_metrics": sorted(set(field_metrics)),
                        },
                        completion_criteria=[
                            f"missing_fields:{','.join(sorted(set(field_metrics))[:8])}"
                        ],
                    )
                )
            if calc_id not in existing_ids and not any(t.id == calc_id for t in new_tasks):
                new_tasks.append(
                    ResearchTask(
                        id=calc_id,
                        type=TaskType.CALCULATION,
                        goal="按缺失字段重算同口径指标",
                        depends=[ret_id]
                        + [
                            t.id
                            for t in new_tasks
                            if t.type == TaskType.RETRIEVAL and t.id != ret_id
                        ],
                        required_tools=["financial_calculator"],
                        metrics=sorted(set(field_metrics))[:8],
                        completion_criteria=["产出定向 CalculationResult"],
                    )
                )
            for peer_code, peer_name in field_tickers.items():
                if peer_code == str(ticker or "").zfill(6):
                    continue
                ptid = f"gap_peer_fields_{peer_code}{suffix}"
                if ptid in existing_ids or any(t.id == ptid for t in new_tasks):
                    continue
                new_tasks.append(
                    ResearchTask(
                        id=ptid,
                        type=TaskType.RETRIEVAL,
                        goal=f"补充 {peer_name} 缺失字段材料",
                        depends=[],
                        required_tools=["financial_retrieval"],
                        retrieval_filters={
                            "company": peer_name,
                            "ticker": peer_code,
                            "period": period_label,
                            "document_type": ["annual_report", "announcement"],
                            "topic": "peer_compare",
                            "required_metrics": sorted(set(field_metrics)),
                        },
                        completion_criteria=[f"{peer_code} missing fields covered"],
                    )
                )

        aspects = [str(a) for a in unanswered_aspects if a]
        # 规范化 LLM 长句 aspect → 标准焦点标签
        normalized_aspects: list[str] = []
        alias_map = {
            "peer": "peer_comparison",
            "对比": "peer_comparison",
            "竞争": "competition",
            "增长": "growth",
            "盈利": "profitability",
            "估值": "valuation",
            "风险": "risk",
        }
        for aspect in aspects:
            low = aspect.lower()
            matched = None
            for key, value in alias_map.items():
                if key in low:
                    matched = value
                    break
            if matched:
                normalized_aspects.append(matched)
            elif aspect in {
                "peer_comparison",
                "competition",
                "business_quality",
                "risk",
                "bank_metrics",
                "growth",
                "profitability",
                "financials",
                "valuation",
                "general",
            }:
                normalized_aspects.append(aspect)
        aspects = list(dict.fromkeys(normalized_aspects)) or aspects[:3]
        for aspect in aspects:
            tid = f"gap_{aspect}{suffix}".replace(" ", "_")[:48]
            if tid in existing_ids or any(t.id == tid for t in new_tasks):
                continue
            if aspect == "peer_comparison":
                # 对比缺口：为缺失的对比公司补检索
                for peer in list((existing.compare_entities if existing else []) or []):
                    ptid = f"financial_report_{peer.ticker}{suffix}"
                    if ptid in existing_ids or any(t.id == ptid for t in new_tasks):
                        continue
                    new_tasks.append(
                        ResearchTask(
                            id=ptid,
                            type=TaskType.RETRIEVAL,
                            goal=f"补充检索对比公司{peer.name}财务摘要：{query[:80]}",
                            depends=[],
                            required_tools=["financial_retrieval"],
                            retrieval_filters={
                                "company": peer.name,
                                "ticker": peer.ticker,
                                "period": period_label,
                                "document_type": ["annual_report", "announcement"],
                                "topic": "peer_compare",
                            },
                            completion_criteria=[f"至少一条{peer.name} Evidence"],
                        )
                    )
                continue
            if aspect in {
                "competition",
                "business_quality",
                "risk",
                "bank_metrics",
            }:
                # 定性/银行缺口：只补 topic 检索，不默认塞财务 calc
                new_tasks.append(
                    ResearchTask(
                        id=tid,
                        type=TaskType.RETRIEVAL,
                        goal=f"补充检索以覆盖未回答点「{aspect}」：{query[:100]}",
                        depends=[],
                        required_tools=["financial_retrieval"],
                        retrieval_filters={**filters, "topic": aspect},
                        completion_criteria=[f"覆盖 {aspect} 的 Evidence"],
                    )
                )
            elif aspect in {"growth", "profitability", "financials", "valuation"}:
                # 缺财务数字：补检索 + 计算
                ret_id = f"gap_fin_docs{suffix}"
                if ret_id not in existing_ids and not any(t.id == ret_id for t in new_tasks):
                    new_tasks.append(
                        ResearchTask(
                            id=ret_id,
                            type=TaskType.RETRIEVAL,
                            goal=f"补充财务材料以覆盖未回答点：{aspect}；问题：{query[:80]}",
                            depends=[],
                            required_tools=["financial_retrieval"],
                            retrieval_filters={**filters, "topic": aspect},
                            completion_criteria=["至少一条相关 Evidence"],
                        )
                    )
                calc_id = f"gap_fin_metrics{suffix}"
                if calc_id not in existing_ids and not any(t.id == calc_id for t in new_tasks):
                    new_tasks.append(
                        ResearchTask(
                            id=calc_id,
                            type=TaskType.CALCULATION,
                            goal=f"补充计算以覆盖：{aspect}",
                            depends=[ret_id],
                            required_tools=["financial_calculator"],
                            metrics=["revenue_growth", "cagr", "margin"],
                            completion_criteria=["产出 CalculationResult"],
                        )
                    )
                if aspect == "valuation":
                    val_id = f"gap_valuation{suffix}"
                    if val_id not in existing_ids and not any(t.id == val_id for t in new_tasks):
                        new_tasks.append(
                            ResearchTask(
                                id=val_id,
                                type=TaskType.VALUATION,
                                goal="补充估值分析以回答投资价值问题",
                                depends=[calc_id],
                                required_tools=["financial_calculator"],
                                metrics=["pe", "pb"],
                                method="PE comparison",
                                completion_criteria=["产出估值 Calculation"],
                            )
                        )
            else:
                new_tasks.append(
                    ResearchTask(
                        id=tid,
                        type=TaskType.RETRIEVAL,
                        goal=f"补充检索以覆盖未回答点「{aspect}」：{query[:100]}",
                        depends=[],
                        required_tools=["financial_retrieval"],
                        retrieval_filters={**filters, "topic": aspect},
                        completion_criteria=[f"覆盖 {aspect} 的 Evidence"],
                    )
                )

        if not new_tasks and not tasks:
            # 极端兜底
            new_tasks.append(
                ResearchTask(
                    id=f"gap_general{suffix}",
                    type=TaskType.RETRIEVAL,
                    goal=f"围绕未覆盖问题补充检索：{query[:120]}",
                    depends=[],
                    required_tools=["financial_retrieval"],
                    retrieval_filters=filters,
                    completion_criteria=["至少一条相关 Evidence"],
                )
            )

        # 预算：优先保留已有任务，再按优先级塞入 gap
        budget = max(0, self.max_tasks - len(tasks))
        if len(new_tasks) > budget:
            from financial_agent.planner.validator import task_priority

            new_tasks = sorted(
                new_tasks,
                key=lambda t: (-task_priority(t), t.id or ""),
            )[:budget]

        merged = ResearchPlan(
            entity=company,
            ticker=ticker,
            period=period_label,
            analysis_period=period,
            compare_entities=list(existing.compare_entities if existing else []),
            requirement=(
                existing.requirement
                if existing and existing.requirement
                else build_research_requirement(
                    query=query,
                    entities=[entity],
                    compare_entities=list(
                        existing.compare_entities if existing else []
                    ),
                    period=period,
                    focus_areas=aspects,
                )
            ),
            required_information=list(
                dict.fromkeys(
                    list(existing.required_information if existing else [])
                    + aspects
                )
            ),
            tasks=tasks + new_tasks,
            execution_order=[],
        )
        return validate_plan(
            merged,
            max_tasks=self.max_tasks,
            tool_whitelist=self.tool_whitelist,
            on_overflow="truncate",
        )

    async def _llm_plan(
        self,
        *,
        state: dict[str, Any],
        entity: EntityRef,
        period: DateRange,
        memory: MemorySummary | None,
        repair_hint: str | None = None,
    ) -> ResearchPlan:
        if self.model_router is None:
            raise RuntimeError("未配置 model_router")
        tools = sorted(self.tool_whitelist or [])
        context_state = dict(state)
        if repair_hint:
            context_state["_planner_repair_hint"] = repair_hint
        tool_context = build_tool_context(tools)
        capabilities = list(tool_context.get("tools") or [])
        context_result = self.context_engine.build(
            PLANNER_CONTEXT_POLICY,
            ContextSource(
                state=context_state,
                memory=memory.model_dump() if memory is not None else {},
                capabilities=capabilities,
            ),
        )
        self.last_context_result = context_result
        messages = PLANNER_PROMPT.messages(context_result)
        result = await self.model_router.achat(self.model_alias, messages)
        content = ""
        if hasattr(result, "message") and result.message is not None:
            content = result.message.content or ""
        elif isinstance(result, dict):
            content = str(result.get("content") or result.get("text") or "")
        else:
            content = str(result)
        data = _normalize_plan_payload(_extract_json(content))
        data.setdefault("entity", entity.name)
        data.setdefault("ticker", entity.ticker)
        data.setdefault("period", period.label or f"{period.start}-{period.end}")
        if state.get("requirement"):
            data.setdefault("requirement", state["requirement"])
        preferred = self._preferred_metrics(memory)
        for task in data.get("tasks") or []:
            if task.get("type") in {"calculation", "financial_analysis"} and not task.get(
                "metrics"
            ):
                task["metrics"] = preferred
        plan = ResearchPlan.model_validate(data)
        plan = validate_plan(
            plan,
            max_tasks=self.max_tasks,
            tool_whitelist=self.tool_whitelist,
            on_overflow="truncate",
        )
        # LLM 计划可能忽略竞争/业务焦点：强制补齐任务并压住 exotic metrics
        focus = list((state.get("intent") or {}).get("focus_areas") or [])
        if not focus:
            focus = infer_focus_areas(str(state.get("query") or ""))
        peers = self._compare_entities_from_state(state, entity)
        return self.ensure_focus_coverage(
            plan,
            query=str(state.get("query") or ""),
            entity=entity,
            period=period,
            focus_areas=focus,
            memory=memory,
            compare_entities=peers,
        )

    def _compare_entities_from_state(
        self,
        state: dict[str, Any] | None,
        entity: EntityRef,
    ) -> list[EntityRef]:
        state = state or {}
        raw = (
            state.get("compare_entities")
            or (state.get("intent") or {}).get("compare_entities")
            or (state.get("plan") or {}).get("compare_entities")
            or []
        )
        peers: list[EntityRef] = []
        for item in raw:
            try:
                ref = item if isinstance(item, EntityRef) else EntityRef.model_validate(item)
            except Exception:  # noqa: BLE001
                continue
            if ref.ticker and ref.ticker != entity.ticker:
                peers.append(ref)
        return peers[:2]

    def ensure_focus_coverage(
        self,
        plan: ResearchPlan,
        *,
        query: str,
        entity: EntityRef,
        period: DateRange,
        focus_areas: list[str],
        memory: MemorySummary | None = None,
        compare_entities: list[EntityRef] | None = None,
    ) -> ResearchPlan:
        """确保 focus 对应任务存在；财务 metrics 回落默认值；银行指标声明进计划。"""
        from financial_agent.executor.capabilities import (
            BANK_METRICS,
            DEFAULT_FINANCIAL_METRICS,
        )

        focus = list(focus_areas or [])
        tasks = list(plan.tasks)
        ids = {t.id for t in tasks}
        company = entity.name
        ticker = entity.ticker
        period_label = period.label or f"{period.start}-{period.end}"
        peers = [
            e
            for e in (compare_entities or plan.compare_entities or [])
            if e.ticker and e.ticker != ticker
        ][:2]
        filters = {
            "company": company,
            "ticker": ticker,
            "period": period_label,
            "document_type": ["annual_report", "announcement"],
        }

        def _has_topic(topic: str) -> bool:
            for t in tasks:
                rf = t.retrieval_filters or {}
                if rf.get("topic") == topic:
                    return True
                if topic in (t.id or "") or topic in (t.goal or ""):
                    return True
            return False

        if "competition" in focus and not _has_topic("competition"):
            tasks.insert(
                0,
                ResearchTask(
                    id="competition_research",
                    type=TaskType.RETRIEVAL,
                    goal=f"检索{company}行业竞争格局与对手比较",
                    depends=[],
                    required_tools=["financial_retrieval"],
                    retrieval_filters={**filters, "topic": "competition"},
                    completion_criteria=["至少一条竞争相关 Evidence"],
                ),
            )
            ids.add("competition_research")

        # 双公司对比：确保每个对比实体都有独立检索任务
        need_compare = bool(peers) and (
            "peer_comparison" in focus or is_comparison_query(query)
        )
        if need_compare:
            for peer in peers:
                tid = f"financial_report_{peer.ticker}"
                if tid in ids:
                    continue
                tasks.append(
                    ResearchTask(
                        id=tid,
                        type=TaskType.RETRIEVAL,
                        goal=(
                            f"获取对比公司{peer.name}（{peer.ticker}）财务摘要，"
                            f"支撑与{company}横向比较"
                        ),
                        depends=[],
                        required_tools=["financial_retrieval"],
                        retrieval_filters={
                            "company": peer.name,
                            "ticker": peer.ticker,
                            "period": period_label,
                            "document_type": ["annual_report", "announcement"],
                            "topic": "peer_compare",
                        },
                        completion_criteria=[f"至少一条{peer.name}相关 Evidence"],
                    )
                )
                ids.add(tid)
            # 计算任务依赖对比方检索
            peer_ids = [f"financial_report_{p.ticker}" for p in peers]
            for t in tasks:
                if t.type in {TaskType.CALCULATION, TaskType.FINANCIAL_ANALYSIS}:
                    deps = list(t.depends or [])
                    for pid in peer_ids:
                        if pid not in deps and pid in ids:
                            deps.append(pid)
                    t.depends = deps

        if "business_quality" in focus and not _has_topic("business_quality"):
            tasks.append(
                ResearchTask(
                    id="business_quality_research",
                    type=TaskType.RETRIEVAL,
                    goal=f"检索{company}经营质量/业务结构材料",
                    depends=[],
                    required_tools=["financial_retrieval"],
                    retrieval_filters={**filters, "topic": "business_quality"},
                    completion_criteria=["至少一条经营质量相关 Evidence"],
                )
            )
        if "risk" in focus and not _has_topic("risk"):
            tasks.append(
                ResearchTask(
                    id="risk_research",
                    type=TaskType.RETRIEVAL,
                    goal=f"检索{company}主要风险因素",
                    depends=[],
                    required_tools=["financial_retrieval"],
                    retrieval_filters={**filters, "topic": "risk"},
                    completion_criteria=["至少一条风险相关 Evidence"],
                )
            )
        if "bank_metrics" in focus:
            # 声明银行指标任务：由 FinancialExecutor 产出缺口 Claim
            if "bank_metrics_gap" not in ids:
                dep = next(
                    (
                        t.id
                        for t in tasks
                        if t.type
                        in {TaskType.RETRIEVAL, TaskType.RESEARCH}
                    ),
                    None,
                )
                tasks.append(
                    ResearchTask(
                        id="bank_metrics_gap",
                        type=TaskType.FINANCIAL_ANALYSIS,
                        goal="声明银行监管指标（不良/资本充足/净息差）数据缺口，禁止用营收冒充",
                        depends=[dep] if dep else [],
                        required_tools=["financial_calculator"],
                        metrics=sorted(BANK_METRICS),
                        completion_criteria=["产出银行指标缺口说明 Claim"],
                    )
                )

        # 压住 exotic metrics
        for t in tasks:
            if t.type in {TaskType.CALCULATION, TaskType.FINANCIAL_ANALYSIS}:
                if t.id == "bank_metrics_gap":
                    continue
                from financial_agent.executor.capabilities import normalize_metrics

                norm, _ = normalize_metrics(
                    t.metrics,
                    task_type=t.type,
                    fallback=DEFAULT_FINANCIAL_METRICS,
                )
                t.metrics = norm or list(DEFAULT_FINANCIAL_METRICS)

        plan.tasks = tasks
        plan.compare_entities = peers or list(plan.compare_entities or [])
        if plan.requirement is None:
            plan.requirement = build_research_requirement(
                query=query,
                entities=[entity],
                compare_entities=plan.compare_entities,
                period=period,
                focus_areas=focus,
            )
        plan.execution_order = []
        return self._finalize_plan(
            validate_plan(
                plan,
                max_tasks=self.max_tasks,
                tool_whitelist=self.tool_whitelist,
                on_overflow="truncate",
            )
        )

    async def create_plan(
        self,
        *,
        query: str,
        entity: EntityRef | None = None,
        period: DateRange | None = None,
        memory: MemorySummary | None = None,
        state: dict[str, Any] | None = None,
    ) -> ResearchPlan:
        self.last_llm_called = False
        self.last_context_result = None
        ent = entity or self.resolve_entity(query)
        per = period or self.resolve_period(query)
        state_payload = dict(state or {})
        state_payload.setdefault("query", query)
        state_payload.setdefault("entity", ent.model_dump())
        state_payload.setdefault("analysis_period", per.model_dump())
        peers = self._compare_entities_from_state(state_payload, ent)
        # 优先使用 resolve 产出的 intent_context.focus_area
        ic = (state_payload.get("context") or {}).get("intent_context") or {}
        focus_from_ctx = list((ic.get("intent") or {}).get("focus_area") or [])
        intent = self.resolve_intent(query, compare_entities=peers)
        if focus_from_ctx:
            intent.focus_areas = focus_from_ctx
        raw_requirement = (
            state_payload.get("requirement")
            or (state_payload.get("intent") or {}).get("requirement")
            or ((state_payload.get("context") or {}).get("intent_context") or {}).get(
                "requirement"
            )
        )
        requirement = (
            ResearchRequirement.model_validate(raw_requirement)
            if raw_requirement
            else build_research_requirement(
                query=query,
                entities=[ent],
                compare_entities=peers,
                period=per,
                focus_areas=intent.focus_areas,
            )
        )
        intent.requirement = requirement
        state_payload["intent"] = intent.model_dump()
        state_payload["requirement"] = requirement.model_dump()
        state_payload["compare_entities"] = [p.model_dump() for p in peers]

        # Capability Mapping：规划前解析能力计划
        schema_raw = dict(
            state_payload.get("requirement_schema")
            or ic.get("requirement_schema")
            or {}
        )
        framework_raw = dict(
            state_payload.get("research_framework")
            or ic.get("research_framework")
            or {}
        )
        cap_raw = dict(
            state_payload.get("capability_plan") or ic.get("capability_plan") or {}
        )
        cap_plan, annotated_schema = self._ensure_capability_plan(
            query=query,
            entity=ent,
            period=per,
            focus_areas=intent.focus_areas,
            compare_entities=peers,
            requirement_schema=schema_raw or None,
            research_framework=framework_raw or None,
            capability_plan=cap_raw or None,
        )
        state_payload["requirement_schema"] = annotated_schema.model_dump()
        state_payload["capability_plan"] = cap_plan.model_dump()
        if framework_raw:
            state_payload["research_framework"] = framework_raw
        proc_raw = dict(
            state_payload.get("research_procedure")
            or ic.get("research_procedure")
            or {}
        )

        capability_base = self.build_capability_driven_plan(
            query=query,
            entity=ent,
            period=per,
            requirement=requirement,
            requirement_schema=annotated_schema.model_dump(),
            research_framework=framework_raw or None,
            capability_plan=cap_plan.model_dump(),
            research_procedure=proc_raw or None,
            focus_areas=intent.focus_areas,
            compare_entities=peers,
        )
        state_payload["research_procedure"] = dict(
            capability_base.research_procedure or {}
        )

        if memory is not None:
            state_payload.setdefault("memory_summary", memory.model_dump())
            state_payload.setdefault(
                "context",
                {
                    **dict(state_payload.get("context") or {}),
                    "memory_context": memory.model_dump(),
                },
            )

        unanswered = list(state_payload.get("unanswered_aspects") or [])
        replan_count = int(state_payload.get("replan_count") or 0)
        advice = state_payload.get("replan_advice") or {}
        if unanswered and replan_count > 0:
            existing_raw = state_payload.get("plan")
            existing = (
                ResearchPlan.model_validate(existing_raw)
                if existing_raw
                else None
            )
            try:
                missing_fields = list(
                    (state_payload.get("metadata") or {}).get("missing_fields")
                    or (state_payload.get("metadata") or {})
                    .get("evidence_completeness", {})
                    .get("missing_fields")
                    or []
                )
                # 仅对仍有 capability 的缺口生成任务；unsupported 不造假 retrieval
                supported_missing = [
                    m
                    for m in missing_fields
                    if isinstance(m, dict)
                    and str(m.get("metric") or m.get("topic") or "")
                    not in set(cap_plan.blocked_requirements)
                ]
                gap = self.build_gap_plan(
                    query=query,
                    entity=ent,
                    period=per,
                    unanswered_aspects=unanswered,
                    existing=existing or capability_base,
                    replan_index=replan_count,
                    missing_fields=supported_missing or missing_fields,
                    research_procedure=state_payload.get("research_procedure"),
                    task_status=dict(state_payload.get("task_status") or {}),
                )
                gap = gap.model_copy(
                    update={
                        "capability_plan": cap_plan.model_dump(),
                        "research_procedure": dict(
                            capability_base.research_procedure or {}
                        ),
                    }
                )
                goals = [
                    str(g)
                    for g in (advice.get("suggested_retrieval_goals") or [])
                    if str(g).strip()
                ]
                if goals:
                    gap = self._apply_replan_goal_hints(gap, goals)
                # replan 仍可 LLM 润色 gap goal（结构冻结）
                if self.model_router is not None:
                    try:
                        llm_plan = await self._llm_plan(
                            state=state_payload, entity=ent, period=per, memory=memory
                        )
                        self.last_llm_called = True
                        return self._finalize_plan(self._apply_llm_polish(gap, llm_plan))
                    except Exception:  # noqa: BLE001
                        pass
                return self._finalize_plan(gap)
            except Exception:  # noqa: BLE001
                return self._finalize_plan(capability_base)

        # 优先消费 resolve 已产出的 intent_solution 编译结果
        intent_solution = state_payload.get("intent_solution")
        if isinstance(intent_solution, dict) and intent_solution.get("focus_areas"):
            try:
                compiled = self.compile_solution_to_plan(
                    query=query,
                    entity=ent,
                    period=per,
                    intent_solution=intent_solution,
                    compare_entities=peers,
                    memory=memory,
                    state=state_payload,
                )
                capability_base = compiled
            except Exception:  # noqa: BLE001
                pass

        if self.model_router is not None:
            try:
                llm_plan = await self._llm_plan(
                    state=state_payload, entity=ent, period=per, memory=memory
                )
                self.last_llm_called = True
                return self._finalize_plan(
                    self._apply_llm_polish(capability_base, llm_plan)
                )
            except Exception as first_exc:  # noqa: BLE001
                try:
                    llm_plan = await self._llm_plan(
                        state=state_payload,
                        entity=ent,
                        period=per,
                        memory=memory,
                        repair_hint=str(first_exc),
                    )
                    self.last_llm_called = True
                    return self._finalize_plan(
                        self._apply_llm_polish(capability_base, llm_plan)
                    )
                except Exception:  # noqa: BLE001
                    pass

        return self._finalize_plan(capability_base)

    def plan_to_json(self, plan: ResearchPlan) -> str:
        return json.dumps(plan.model_dump(mode="json"), ensure_ascii=False, indent=2)
