"""金融研究通用 ContextProvider。"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from agent_base.context import ContextItem

from financial_agent.context.contracts import ContextSource, ContextSpec
from financial_agent.context.providers.base import ContextProviderRegistry


def _plain(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _json(value: Any) -> str:
    return json.dumps(_plain(value), ensure_ascii=False, default=str)


def _item(spec: ContextSpec, content: str) -> list[ContextItem]:
    text = str(content or "").strip()
    if not text:
        return []
    return [
        ContextItem(
            id=spec.item_id,
            type=spec.type,
            content=text,
            priority=spec.priority,
        )
    ]


def _intent_context(state: Mapping[str, Any]) -> Mapping[str, Any]:
    context = state.get("context") or {}
    value = context.get("intent_context") or {}
    return value if isinstance(value, Mapping) else {}


def provide_question(source: ContextSource, spec: ContextSpec) -> list[ContextItem]:
    return _item(spec, str(source.state.get("query") or ""))


def provide_intent_requirements(
    source: ContextSource,
    spec: ContextSpec,
) -> list[ContextItem]:
    intent_context = _intent_context(source.state)
    payload = {
        "intent": source.state.get("intent")
        or intent_context.get("intent")
        or {},
        "research_requirements": intent_context.get("research_requirements") or {},
        "requirement": source.state.get("requirement")
        or intent_context.get("requirement")
        or {},
    }
    return _item(spec, _json(payload))


def provide_research_framework(
    source: ContextSource,
    spec: ContextSpec,
) -> list[ContextItem]:
    intent_context = _intent_context(source.state)
    framework = (
        source.state.get("research_framework")
        or intent_context.get("research_framework")
        or {}
    )
    # 摘要：question_type + dimensions；空框架也给占位，满足 required
    dims = []
    for dim in list((framework or {}).get("dimensions") or [])[:8]:
        if not isinstance(dim, Mapping):
            continue
        dims.append(
            {
                "name": dim.get("name"),
                "objective": dim.get("objective"),
                "required_metrics": list(dim.get("required_metrics") or [])[:8],
                "required_topics": list(dim.get("required_topics") or [])[:6],
            }
        )
    payload = {
        "research_question": (framework or {}).get("research_question")
        or source.state.get("query"),
        "question_type": (framework or {}).get("question_type") or "unknown",
        "dimensions": dims,
    }
    return _item(spec, _json(payload))


def provide_requirement_schema(
    source: ContextSource,
    spec: ContextSpec,
) -> list[ContextItem]:
    intent_context = _intent_context(source.state)
    schema = (
        source.state.get("requirement_schema")
        or intent_context.get("requirement_schema")
        or {}
    )
    reqs = []
    for item in list((schema or {}).get("requirements") or [])[:40]:
        if not isinstance(item, Mapping) or item.get("required") is False:
            continue
        reqs.append(
            {
                "entity": item.get("entity"),
                "metric": item.get("metric"),
                "periods": item.get("periods") or [],
                "topic": item.get("topic"),
                "dimension": item.get("dimension"),
                "required": True,
            }
        )
    payload = {
        "question_type": (schema or {}).get("question_type") or "unknown",
        "research_question": (schema or {}).get("research_question")
        or source.state.get("query"),
        "requirements": reqs,
    }
    return _item(spec, _json(payload))


def provide_facts(source: ContextSource, spec: ContextSpec) -> list[ContextItem]:
    max_items = int(spec.options.get("max_items", 40))
    values = []
    for raw in list(source.state.get("facts") or [])[:max_items]:
        if not isinstance(raw, Mapping):
            continue
        values.append(
            {
                "fact_id": raw.get("fact_id") or raw.get("id"),
                "ticker": raw.get("ticker"),
                "metric": raw.get("metric") or raw.get("field"),
                "period": raw.get("period"),
                "value": raw.get("value"),
                "unit": raw.get("unit"),
                "source_evidence_id": raw.get("source_evidence_id"),
            }
        )
    # 空列表也返回，避免 Report required facts 因尚无事实而整节点失败
    return _item(spec, _json(values))


def provide_capability_plan(
    source: ContextSource,
    spec: ContextSpec,
) -> list[ContextItem]:
    intent_context = _intent_context(source.state)
    plan = (
        source.state.get("capability_plan")
        or intent_context.get("capability_plan")
        or (source.state.get("metadata") or {}).get("capability_plan")
        or {}
    )
    assignments = []
    for raw in list((plan or {}).get("assignments") or [])[:40]:
        if not isinstance(raw, Mapping):
            continue
        assignments.append(
            {
                "requirement_id": raw.get("requirement_id"),
                "capability_id": raw.get("capability_id"),
                "executor": raw.get("executor"),
                "matched": raw.get("matched"),
                "status": raw.get("status"),
                "reason": raw.get("reason"),
                "metric": raw.get("metric"),
                "topic": raw.get("topic"),
            }
        )
    payload = {
        "question_type": (plan or {}).get("question_type"),
        "coverage_score": (plan or {}).get("coverage_score"),
        "blocked_requirements": list((plan or {}).get("blocked_requirements") or [])[
            :20
        ],
        "assignments": assignments,
    }
    return _item(spec, _json(payload))


def provide_research_capabilities(
    source: ContextSource,
    spec: ContextSpec,
) -> list[ContextItem]:
    from financial_agent.research.capabilities import get_default_registry

    caps = []
    for cap in get_default_registry().list():
        caps.append(
            {
                "id": cap.id,
                "name": cap.name,
                "requirement_types": list(cap.requirement_types),
                "supported_metrics": list(cap.supported_metrics)[:12],
                "supported_topics": list(cap.supported_topics)[:12],
                "executor": cap.executor,
                "task_type": cap.task_type,
            }
        )
    return _item(spec, _json({"research_capabilities": caps}))


def provide_research_procedure(
    source: ContextSource,
    spec: ContextSpec,
) -> list[ContextItem]:
    """Procedure 摘要：禁止 raw DAG dump。"""
    intent_context = _intent_context(source.state)
    proc = (
        source.state.get("research_procedure")
        or intent_context.get("research_procedure")
        or (source.state.get("metadata") or {}).get("research_procedure")
        or {}
    )
    steps = []
    for raw in list((proc or {}).get("steps") or [])[:12]:
        if not isinstance(raw, Mapping):
            continue
        steps.append(
            {
                "id": raw.get("id"),
                "objective": raw.get("objective"),
                "capability_id": raw.get("capability_id"),
                "depends_on": list(raw.get("depends_on") or [])[:6],
                "status": raw.get("status"),
                "required": raw.get("required", True),
            }
        )
    completion = (source.state.get("metadata") or {}).get("procedure_completion") or {}
    payload = {
        "question_type": (proc or {}).get("question_type"),
        "execution_order": list((proc or {}).get("execution_order") or [])[:12],
        "steps": steps,
        "procedure_completion": completion.get("procedure_completion") or {},
        "blocked_steps": list(completion.get("blocked_steps") or [])[:12],
    }
    return _item(spec, _json(payload))


def provide_facts_coverage(
    source: ContextSource,
    spec: ContextSpec,
) -> list[ContextItem]:
    meta = source.state.get("metadata") or {}
    completeness = meta.get("evidence_completeness") or {}
    payload = {
        "coverage": completeness.get("coverage") or {},
        "missing_fields": list(
            completeness.get("missing_fields") or meta.get("missing_fields") or []
        )[:30],
        "fact_count": len(source.state.get("facts") or []),
        "requirement_schema": {
            "question_type": (source.state.get("requirement_schema") or {}).get(
                "question_type"
            ),
            "required_count": len(
                [
                    r
                    for r in (source.state.get("requirement_schema") or {}).get(
                        "requirements"
                    )
                    or []
                    if isinstance(r, Mapping) and r.get("required", True)
                ]
            ),
        },
    }
    return _item(spec, _json(payload))


def provide_user_requirements(
    source: ContextSource,
    spec: ContextSpec,
) -> list[ContextItem]:
    intent_context = _intent_context(source.state)
    intent = source.state.get("intent") or {}
    payload = {
        "goal": intent.get("goal") if isinstance(intent, Mapping) else None,
        "focus_areas": (
            list(intent.get("focus_areas") or [])
            if isinstance(intent, Mapping)
            else []
        ),
        "compare_entities": source.state.get("compare_entities") or [],
        "constraints": intent_context.get("constraints") or {},
    }
    return _item(spec, _json(payload))


def provide_entity(source: ContextSource, spec: ContextSpec) -> list[ContextItem]:
    payload = {
        "primary": source.state.get("entity") or {},
        "compare_entities": source.state.get("compare_entities") or [],
    }
    return _item(spec, _json(payload))


def provide_time_range(source: ContextSource, spec: ContextSpec) -> list[ContextItem]:
    period = source.state.get("analysis_period") or {}
    if not period:
        plan = source.state.get("plan") or {}
        period = {"label": plan.get("period")} if isinstance(plan, Mapping) else {}
    return _item(spec, _json(period))


def provide_constraints(source: ContextSource, spec: ContextSpec) -> list[ContextItem]:
    intent_context = _intent_context(source.state)
    constraints = dict(intent_context.get("constraints") or {})
    preferences = list(source.memory.get("preferences") or [])
    if preferences:
        constraints["relevant_preferences"] = preferences[:8]
    return _item(spec, _json(constraints)) if constraints else []


def provide_planning_history(
    source: ContextSource,
    spec: ContextSpec,
) -> list[ContextItem]:
    state = source.state
    gaps = list(state.get("unanswered_aspects") or [])
    repair_hint = str(state.get("_planner_repair_hint") or "").strip()
    replan_count = int(state.get("replan_count") or 0)
    advice = state.get("replan_advice") or {}
    if not isinstance(advice, Mapping):
        advice = {}
    if not gaps and not repair_hint and replan_count <= 0 and not advice:
        return []
    advice_aspects = list(advice.get("unanswered_aspects") or [])
    advice_goals = list(advice.get("suggested_retrieval_goals") or [])
    payload = {
        "replan_count": replan_count,
        "unanswered_aspects": list(dict.fromkeys([*gaps, *advice_aspects])),
        "repair_hint": repair_hint or None,
        "replan_advice": {
            "reason": advice.get("reason"),
            "unanswered_aspects": advice_aspects,
            "suggested_retrieval_goals": advice_goals,
            "priority_gaps": list(advice.get("priority_gaps") or []),
        }
        if advice
        else None,
    }
    return _item(spec, _json(payload))


def provide_capabilities(source: ContextSource, spec: ContextSpec) -> list[ContextItem]:
    capabilities: list[dict[str, Any]] = []
    for raw in source.capabilities:
        if isinstance(raw, Mapping):
            capabilities.append(
                {
                    "name": raw.get("name"),
                    "description": raw.get("description"),
                }
            )
        else:
            capabilities.append({"name": str(raw)})
    return _item(spec, _json({"capabilities": capabilities}))


def provide_plan_summary(source: ContextSource, spec: ContextSpec) -> list[ContextItem]:
    plan = source.state.get("plan") or {}
    if not isinstance(plan, Mapping):
        return []
    tasks = []
    for task in list(plan.get("tasks") or []):
        if not isinstance(task, Mapping):
            continue
        tasks.append(
            {
                "id": task.get("id") or task.get("task_id"),
                "type": task.get("type"),
                "goal": task.get("goal") or task.get("objective"),
                "status": (source.state.get("task_status") or {}).get(
                    task.get("id") or task.get("task_id")
                ),
            }
        )
    payload = {
        "entity": plan.get("entity"),
        "ticker": plan.get("ticker"),
        "period": plan.get("period"),
        "tasks": tasks,
    }
    return _item(spec, _json(payload))


def provide_claims(source: ContextSource, spec: ContextSpec) -> list[ContextItem]:
    max_items = int(spec.options.get("max_items", 20))
    claims = list(source.state.get("claims") or [])[:max_items]
    return _item(spec, _json(claims)) if claims else []


def _referenced_evidence_ids(state: Mapping[str, Any]) -> set[str]:
    ids: set[str] = set()
    for claim in state.get("claims") or []:
        if isinstance(claim, Mapping):
            ids.update(str(x) for x in (claim.get("evidence_ids") or []))
    return ids


def provide_evidence(source: ContextSource, spec: ContextSpec) -> list[ContextItem]:
    max_items = int(spec.options.get("max_items", 12))
    snippet_chars = int(spec.options.get("snippet_chars", 500))
    refs = _referenced_evidence_ids(source.state)
    raw_items = list(source.state.get("evidence_ledger") or [])
    raw_items.sort(
        key=lambda e: (
            0
            if isinstance(e, Mapping) and str(e.get("id")) in refs
            else 1
        )
    )
    evidence: list[dict[str, Any]] = []
    for raw in raw_items[:max_items]:
        if not isinstance(raw, Mapping):
            continue
        metadata = raw.get("metadata") or {}
        evidence.append(
            {
                "id": raw.get("id"),
                "source": raw.get("source"),
                "document": raw.get("document"),
                "date": raw.get("date"),
                "period": raw.get("period"),
                "page": raw.get("page"),
                "url": metadata.get("url") if isinstance(metadata, Mapping) else None,
                "content": str(raw.get("content") or "")[:snippet_chars],
            }
        )
    return _item(spec, _json(evidence)) if evidence else []


def provide_evidence_summary(
    source: ContextSource,
    spec: ContextSpec,
) -> list[ContextItem]:
    max_items = int(spec.options.get("max_items", 12))
    summary: list[dict[str, Any]] = []
    for raw in list(source.state.get("evidence_ledger") or [])[:max_items]:
        if not isinstance(raw, Mapping):
            continue
        metadata = raw.get("metadata") or {}
        summary.append(
            {
                "id": raw.get("id"),
                "source": raw.get("source"),
                "document": raw.get("document"),
                "date": raw.get("date"),
                "page": raw.get("page"),
                "url": metadata.get("url") if isinstance(metadata, Mapping) else None,
            }
        )
    return _item(spec, _json(summary)) if summary else []


def provide_calculations(source: ContextSource, spec: ContextSpec) -> list[ContextItem]:
    max_items = int(spec.options.get("max_items", 12))
    values: list[dict[str, Any]] = []
    for raw in list(source.state.get("calculations") or [])[:max_items]:
        if not isinstance(raw, Mapping):
            continue
        values.append(
            {
                "id": raw.get("id"),
                "metric": raw.get("metric"),
                "value": raw.get("value"),
                "unit": raw.get("unit"),
                "period": raw.get("period"),
                "formula": raw.get("formula"),
                "source_evidence_ids": raw.get("source_evidence_ids") or [],
            }
        )
    return _item(spec, _json(values)) if values else []


def provide_analysis_signals(
    source: ContextSource, spec: ContextSpec
) -> list[ContextItem]:
    max_items = int(spec.options.get("max_items", 16))
    values: list[dict[str, Any]] = []
    for raw in list(source.state.get("analysis_signals") or [])[:max_items]:
        if not isinstance(raw, Mapping):
            continue
        values.append(
            {
                "id": raw.get("id"),
                "domain": raw.get("domain"),
                "name": raw.get("name"),
                "label": raw.get("label"),
                "confidence": raw.get("confidence"),
                "drivers": raw.get("drivers") or [],
                "risks": raw.get("risks") or [],
                "inputs": raw.get("inputs") or {},
                "calculation_ids": raw.get("calculation_ids") or [],
                "fact_ids": raw.get("fact_ids") or [],
                "method": raw.get("method"),
            }
        )
    return _item(spec, _json(values)) if values else []


def provide_scenarios(source: ContextSource, spec: ContextSpec) -> list[ContextItem]:
    max_items = int(spec.options.get("max_items", 3))
    values: list[dict[str, Any]] = []
    for raw in list(source.state.get("scenarios") or [])[:max_items]:
        if not isinstance(raw, Mapping):
            continue
        values.append(
            {
                "id": raw.get("id"),
                "name": raw.get("name"),
                "horizon": raw.get("horizon"),
                "assumptions": list(raw.get("assumptions") or [])[:6],
                "drivers": list(raw.get("drivers") or [])[:6],
                "evidence_ids": list(raw.get("evidence_ids") or [])[:6],
                "implied_metrics": raw.get("implied_metrics") or {},
                "risks": list(raw.get("risks") or [])[:6],
                "supporting_signal_ids": raw.get("supporting_signal_ids") or [],
            }
        )
    return _item(spec, _json(values)) if values else []


def provide_research_thesis(
    source: ContextSource, spec: ContextSpec
) -> list[ContextItem]:
    thesis = source.state.get("research_thesis")
    if not isinstance(thesis, Mapping):
        return []
    payload = {
        "id": thesis.get("id"),
        "statement": thesis.get("statement"),
        "supporting_points": list(thesis.get("supporting_points") or [])[:8],
        "risks": list(thesis.get("risks") or [])[:8],
        "confidence": thesis.get("confidence"),
        "counter_arguments": list(thesis.get("counter_arguments") or [])[:6],
        "key_unknowns": list(thesis.get("key_unknowns") or [])[:6],
        "validation_questions": list(thesis.get("validation_questions") or [])[:6],
        "supporting_signal_ids": thesis.get("supporting_signal_ids") or [],
        "supporting_evidence_ids": thesis.get("supporting_evidence_ids") or [],
    }
    return _item(spec, _json(payload))


def provide_research_drivers(
    source: ContextSource, spec: ContextSpec
) -> list[ContextItem]:
    max_items = int(spec.options.get("max_items", 10))
    values: list[dict[str, Any]] = []
    for raw in list(source.state.get("research_drivers") or [])[:max_items]:
        if not isinstance(raw, Mapping):
            continue
        values.append(
            {
                "id": raw.get("id"),
                "signal_name": raw.get("signal_name"),
                "driver": raw.get("driver"),
                "mechanism": raw.get("mechanism"),
                "impact": raw.get("impact"),
                "evidence_ids": list(raw.get("evidence_ids") or [])[:6],
                "confidence": raw.get("confidence"),
            }
        )
    return _item(spec, _json(values)) if values else []


def provide_counter_check(
    source: ContextSource, spec: ContextSpec
) -> list[ContextItem]:
    counter = source.state.get("counter_check")
    if not isinstance(counter, Mapping):
        return []
    payload = {
        "challenges": list(counter.get("challenges") or [])[:6],
        "falsifiers": list(counter.get("falsifiers") or [])[:6],
        "unresolved": list(counter.get("unresolved") or [])[:6],
        "suggested_retrieval_goals": list(
            counter.get("suggested_retrieval_goals") or []
        )[:6],
    }
    return _item(spec, _json(payload))


def provide_evidence_annotations(
    source: ContextSource, spec: ContextSpec
) -> list[ContextItem]:
    max_items = int(spec.options.get("max_items", 12))
    values: list[dict[str, Any]] = []
    for raw in list(source.state.get("evidence_annotations") or [])[:max_items]:
        if not isinstance(raw, Mapping):
            continue
        values.append(
            {
                "evidence_id": raw.get("evidence_id"),
                "research_topic": raw.get("research_topic"),
                "domain": raw.get("domain"),
                "relevance": raw.get("relevance"),
                "supports": list(raw.get("supports") or [])[:6],
                "stance": raw.get("stance"),
            }
        )
    return _item(spec, _json(values)) if values else []


def provide_limitations(source: ContextSource, spec: ContextSpec) -> list[ContextItem]:
    report = source.state.get("report") or {}
    report_limitations = (
        list(report.get("limitations") or []) if isinstance(report, Mapping) else []
    )
    payload = {
        "limitations": list(
            dict.fromkeys(
                [str(x) for x in list(source.state.get("warnings") or []) + report_limitations]
            )
        )[:20],
        "task_status": source.state.get("task_status") or {},
    }
    if not payload["limitations"] and not payload["task_status"]:
        return []
    return _item(spec, _json(payload))


def provide_candidate_answer(
    source: ContextSource,
    spec: ContextSpec,
) -> list[ContextItem]:
    report = source.state.get("report") or {}
    if not isinstance(report, Mapping):
        return []
    sections = []
    max_sections = int(spec.options.get("max_sections", 10))
    section_chars = int(spec.options.get("section_chars", 900))
    for section in list(report.get("sections") or [])[:max_sections]:
        if isinstance(section, Mapping):
            sections.append(
                {
                    "title": section.get("title"),
                    "content": str(section.get("content") or "")[:section_chars],
                }
            )
    payload = {
        "title": report.get("title"),
        "executive_summary": str(report.get("executive_summary") or "")[:1200],
        "sections": sections,
        "limitations": list(report.get("limitations") or [])[:10],
        "unanswered_aspects": list(report.get("unanswered_aspects") or []),
        "status": report.get("status"),
    }
    return _item(spec, _json(payload))


def provide_verification(source: ContextSource, spec: ContextSpec) -> list[ContextItem]:
    value = source.state.get("verification")
    return _item(spec, _json(value)) if value is not None else []


def provide_state_path(source: ContextSource, spec: ContextSpec) -> list[ContextItem]:
    """通用已有状态选择器，新增节点无需新增 Provider 类。"""
    path = str(spec.options.get("path") or "").strip()
    if not path:
        return []
    value: Any = source.state
    for part in path.split("."):
        if not isinstance(value, Mapping) or part not in value:
            return []
        value = value[part]
    return _item(spec, _json(value) if not isinstance(value, str) else value)


def create_default_provider_registry() -> ContextProviderRegistry:
    registry = ContextProviderRegistry()
    providers = {
        "question": provide_question,
        "intent_requirements": provide_intent_requirements,
        "user_requirements": provide_user_requirements,
        "research_framework": provide_research_framework,
        "requirement_schema": provide_requirement_schema,
        "capability_plan": provide_capability_plan,
        "research_capabilities": provide_research_capabilities,
        "research_procedure": provide_research_procedure,
        "entity": provide_entity,
        "time_range": provide_time_range,
        "constraints": provide_constraints,
        "planning_history": provide_planning_history,
        "capabilities": provide_capabilities,
        "plan_summary": provide_plan_summary,
        "claims": provide_claims,
        "evidence": provide_evidence,
        "evidence_summary": provide_evidence_summary,
        "facts": provide_facts,
        "facts_coverage": provide_facts_coverage,
        "calculations": provide_calculations,
        "analysis_signals": provide_analysis_signals,
        "scenarios": provide_scenarios,
        "research_drivers": provide_research_drivers,
        "research_thesis": provide_research_thesis,
        "counter_check": provide_counter_check,
        "evidence_annotations": provide_evidence_annotations,
        "limitations": provide_limitations,
        "candidate_answer": provide_candidate_answer,
        "verification": provide_verification,
        "state_path": provide_state_path,
    }
    for name, provider in providers.items():
        registry.register(name, provider)
    return registry
