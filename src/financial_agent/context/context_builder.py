"""AgentContext 组装：工具/RAG 目录、Memory、意图需求映射。"""

from __future__ import annotations

from typing import Any, Iterable

from financial_agent.evidence.schemas import (
    AgentContext,
    DateRange,
    EntityRef,
    MemorySummary,
    ResearchConstraints,
    ResearchIntent,
    ResearchIntentContext,
    ResearchIntentDetail,
    ResearchRequirements,
)

_TOOL_DESCRIPTIONS: dict[str, str] = {
    "company_resolver": "从用户问题解析 A 股公司名称与 ticker",
    "financial_data": "获取结构化财务数据点",
    "financial_calculator": "基于 Evidence 计算增长/利润率/PE/PB 等指标",
    "financial_retrieval": "检索年报/公告/财务摘要与竞争相关材料",
}

_RAG_CATALOG: list[dict[str, str]] = [
    {
        "name": "industry_rag",
        "description": "查询行业竞争与同业对照资料（经 financial_retrieval）",
    },
    {
        "name": "disclosure_rag",
        "description": "查询公告与披露文件（经 financial_retrieval）",
    },
    {
        "name": "financial_statement_rag",
        "description": "查询财报摘要与财务序列（经 financial_retrieval）",
    },
]


def build_tool_context(whitelist: Iterable[str] | None = None) -> dict[str, Any]:
    names = sorted(set(whitelist or _TOOL_DESCRIPTIONS.keys()))
    tools = [
        {
            "name": name,
            "description": _TOOL_DESCRIPTIONS.get(name, f"工具 {name}"),
        }
        for name in names
    ]
    return {"tools": tools}


def build_rag_context() -> dict[str, Any]:
    return {"rag": list(_RAG_CATALOG), "available_rag": list(_RAG_CATALOG)}


def load_memory_context(store: Any) -> dict[str, Any]:
    """从 ResearchMemoryStore 加载 memory_context。"""
    if store is None:
        return MemorySummary().model_dump()
    summary = store.load_summary()
    if isinstance(summary, MemorySummary):
        return summary.model_dump()
    if isinstance(summary, dict):
        return dict(summary)
    return MemorySummary().model_dump()


def requirements_from_focus(
    focus: list[str] | None,
    *,
    query: str = "",
) -> ResearchRequirements:
    focus_set = set(focus or [])
    q = query or ""
    need_fin = bool(
        {"financials", "growth", "profitability", "valuation", "peer_comparison"}
        & focus_set
    ) or any(k in q for k in ("财务", "营收", "年报", "投资价"))
    need_val = "valuation" in focus_set or any(
        k in q for k in ("估", "投资价", "PE", "PB", "市盈")
    )
    need_comp = "competition" in focus_set or any(
        k in q for k in ("竞争", "格局", "市占", "对手")
    )
    # 投资价值默认打开行业分析位
    need_ind = (
        need_comp
        or need_val
        or "business_quality" in focus_set
        or any(k in q for k in ("行业", "产业", "投资价"))
    )
    need_news = any(k in q for k in ("新闻", "舆情", "近期消息"))
    return ResearchRequirements(
        need_financial_statement=need_fin or need_val,
        need_valuation=need_val,
        need_industry_analysis=need_ind,
        need_competitor_analysis=need_comp or need_val,
        need_news=need_news,
    )


def infer_question_type(query: str, focus: list[str] | None = None) -> str:
    from financial_agent.planner.intent import is_comparison_query

    q = query or ""
    focus = list(focus or [])
    if is_comparison_query(q) or "peer_comparison" in focus:
        return "peer_comparison"
    if any(k in q for k in ("投资价", "估", "贵不")) or "valuation" in focus:
        return "investment_analysis"
    if "competition" in focus or any(k in q for k in ("竞争", "格局")):
        return "competition_analysis"
    if "growth" in focus or any(k in q for k in ("增长", "成长", "CAGR")):
        return "growth_analysis"
    if "profitability" in focus or any(k in q for k in ("盈利", "毛利", "ROE")):
        return "profitability_analysis"
    return "single_company_research"


def infer_horizon(query: str, period: DateRange | dict[str, Any] | None) -> str:
    q = query or ""
    if "三年" in q or "未来三年" in q:
        return "3y"
    if "五年" in q:
        return "5y"
    if isinstance(period, DateRange):
        label = period.label or ""
        start, end = period.start, period.end
    elif isinstance(period, dict):
        label = str(period.get("label") or "")
        start, end = period.get("start"), period.get("end")
    else:
        return "default"
    if start and end:
        try:
            span = int(str(end)[:4]) - int(str(start)[:4])
            if span >= 4:
                return "5y"
            if span >= 2:
                return "3y"
        except ValueError:
            pass
    if "2022-2024" in label:
        return "3y"
    return label or "default"


def build_intent_context(
    *,
    query: str,
    entities: list[EntityRef] | list[dict[str, Any]],
    compare_entities: list[EntityRef] | list[dict[str, Any]] | None = None,
    analysis_period: DateRange | dict[str, Any] | None = None,
    preferences: list[str] | None = None,
    focus_areas: list[str] | None = None,
    question_type: str | None = None,
    goal: str | None = None,
    framework_question_type: str | None = None,
) -> ResearchIntentContext:
    from financial_agent.planner.intent import (
        build_research_requirement,
        infer_focus_areas,
    )

    focus = list(focus_areas) if focus_areas is not None else infer_focus_areas(query)
    qtype = question_type or infer_question_type(query, focus)
    period = (
        analysis_period
        if isinstance(analysis_period, DateRange)
        else DateRange.model_validate(analysis_period or {})
    )
    period.horizon = period.horizon or infer_horizon(query, period)
    ent_models: list[EntityRef] = []
    for e in entities or []:
        ent_models.append(e if isinstance(e, EntityRef) else EntityRef.model_validate(e))
    peers: list[EntityRef] = []
    for e in compare_entities or []:
        peers.append(e if isinstance(e, EntityRef) else EntityRef.model_validate(e))
    from financial_agent.research.capabilities import resolve_capability_plan
    from financial_agent.research.framework import build_research_framework
    from financial_agent.research.procedure import build_research_procedure
    from financial_agent.research.requirements import framework_to_requirements

    req = requirements_from_focus(focus, query=query)
    framework = build_research_framework(
        query=query,
        entities=ent_models,
        compare_entities=peers,
        period=period,
        focus_areas=focus,
        question_type=framework_question_type or None,
    )
    requirement_schema = framework_to_requirements(framework)
    capability_plan, requirement_schema = resolve_capability_plan(requirement_schema)
    research_procedure = build_research_procedure(
        framework, requirement_schema, capability_plan
    )
    requirement = build_research_requirement(
        query=query,
        entities=ent_models,
        compare_entities=peers,
        period=period,
        focus_areas=focus,
    )
    return ResearchIntentContext(
        original_query=query,
        intent=ResearchIntentDetail(
            type=qtype,
            goal=str(goal or query),
            # intent.question_type 保持历史枚举；Framework 用独立 question_type
            question_type=qtype,
            focus_area=focus,
        ),
        entities=ent_models,
        compare_entities=peers,
        analysis_period=period,
        research_requirements=req,
        requirement=requirement,
        constraints=ResearchConstraints(
            user_preferences=list(preferences or []),
            answer_format="structured_report",
        ),
        research_framework=framework.model_dump(),
        requirement_schema=requirement_schema.model_dump(),
        capability_plan=capability_plan.model_dump(),
        research_procedure=research_procedure.model_dump(),
    )


def sync_mirrors_from_intent_context(
    ctx: ResearchIntentContext | dict[str, Any],
) -> dict[str, Any]:
    """从 IntentContext 同步顶层 entity/intent/period 镜像字段。"""
    if isinstance(ctx, dict):
        ctx = ResearchIntentContext.model_validate(ctx)
    primary = ctx.entities[0] if ctx.entities else EntityRef(name="", ticker=None)
    entity = {
        "name": primary.name,
        "ticker": primary.ticker,
        "industry": primary.industry,
        "aliases": list(primary.aliases or []),
        "market": primary.market or "A-share",
    }
    intent = ResearchIntent(
        kind=ctx.intent.type or "single_company_research",
        goal=ctx.intent.goal or ctx.original_query,
        focus_areas=list(ctx.intent.focus_area or []),
        compare_entities=list(ctx.compare_entities or []),
        requirement=ctx.requirement,
    )
    return {
        "entity": entity,
        "compare_entities": [e.model_dump() for e in (ctx.compare_entities or [])],
        "analysis_period": ctx.analysis_period.model_dump(),
        "intent": intent.model_dump(),
        "requirement": ctx.requirement.model_dump(),
        "research_framework": dict(ctx.research_framework or {}),
        "requirement_schema": dict(ctx.requirement_schema or {}),
        "capability_plan": dict(ctx.capability_plan or {}),
        "research_procedure": dict(ctx.research_procedure or {}),
    }


def enrich_agent_context(
    *,
    intent_context: ResearchIntentContext | dict[str, Any] | None,
    memory_store: Any = None,
    tool_whitelist: Iterable[str] | None = None,
    execution_context: dict[str, Any] | None = None,
    existing: dict[str, Any] | None = None,
) -> AgentContext:
    base = dict(existing or {})
    ic = intent_context
    if ic is None:
        ic = base.get("intent_context") or ResearchIntentContext()
    if isinstance(ic, dict):
        ic = ResearchIntentContext.model_validate(ic)
    return AgentContext(
        intent_context=ic,
        memory_context=load_memory_context(memory_store)
        if memory_store is not None
        else dict(base.get("memory_context") or {}),
        tool_context=build_tool_context(tool_whitelist),
        retrieval_context=build_rag_context(),
        execution_context=dict(execution_context or base.get("execution_context") or {}),
    )


def annotate_task_fields(task_dict: dict[str, Any]) -> dict[str, Any]:
    """为计划任务补齐 Phase1 扩展字段。"""
    out = dict(task_dict)
    tid = out.get("id") or out.get("task_id") or ""
    out["id"] = tid
    out["task_id"] = tid
    goal = out.get("goal") or out.get("objective") or ""
    out["goal"] = goal
    out["objective"] = out.get("objective") or goal
    deps = list(out.get("depends") or out.get("dependencies") or [])
    out["depends"] = deps
    out["dependencies"] = deps
    metrics = list(out.get("metrics") or [])
    out["expected_output"] = list(out.get("expected_output") or metrics)
    out.setdefault("required_rag", [])
    out.setdefault("input_context", {})
    out.setdefault("priority", 0)
    topic = (out.get("retrieval_filters") or {}).get("topic")
    if topic in {"competition", "business_quality"} and "industry_rag" not in out[
        "required_rag"
    ]:
        out["required_rag"] = list(out["required_rag"]) + ["industry_rag"]
    if topic == "peer_compare" and "financial_statement_rag" not in out["required_rag"]:
        out["required_rag"] = list(out["required_rag"]) + ["financial_statement_rag"]
    ttype = str(out.get("type") or "")
    if ttype in {"retrieval", "research"} and not out.get("required_tools"):
        out["required_tools"] = ["financial_retrieval"]
    if ttype in {"calculation", "financial_analysis", "valuation"} and not out.get(
        "required_tools"
    ):
        out["required_tools"] = ["financial_calculator"]
    return out
