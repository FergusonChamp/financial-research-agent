"""Framework + Requirements + CapabilityPlan → ResearchProcedure。"""

from __future__ import annotations

from typing import Any

from financial_agent.research.capabilities.registry import (
    CapabilityRegistry,
    get_default_registry,
)
from financial_agent.research.capabilities.schema import CapabilityPlan
from financial_agent.research.framework import ResearchFramework
from financial_agent.research.procedure.compose import compose_steps_from_focus
from financial_agent.research.procedure.execution_graph import topological_order
from financial_agent.research.procedure.schema import ResearchProcedure, ResearchStep
from financial_agent.research.procedure.templates import template_for
from financial_agent.research.requirements import RequirementSchema


def _as_framework(framework: ResearchFramework | dict[str, Any] | None) -> dict[str, Any]:
    if framework is None:
        return {}
    if isinstance(framework, ResearchFramework):
        return framework.model_dump()
    return dict(framework or {})


def _as_schema(requirements: RequirementSchema | dict[str, Any] | None) -> RequirementSchema:
    if isinstance(requirements, RequirementSchema):
        return requirements
    raw = dict(requirements or {})
    raw.setdefault("question_type", "financials_analysis")
    raw.setdefault("research_question", "")
    raw.setdefault("requirements", [])
    return RequirementSchema.model_validate(raw)


def _as_cap_plan(capability_plan: CapabilityPlan | dict[str, Any] | None) -> CapabilityPlan:
    if isinstance(capability_plan, CapabilityPlan):
        return capability_plan
    return CapabilityPlan.model_validate(capability_plan or {})


def _match_requirement_ids(
    schema: RequirementSchema,
    input_keys: list[str],
    *,
    peer_same_metrics: bool,
) -> list[str]:
    """按 metric/topic 名匹配 requirement_ids；peer 步强制同口径 metrics。"""
    keys = set(input_keys or [])
    if not keys:
        return []
    matched: list[str] = []
    entities: set[str] = set()
    for item in schema.requirements:
        if not item.required:
            continue
        key = item.metric or item.topic
        if key and key in keys and item.id:
            matched.append(item.id)
            if item.entity:
                entities.add(item.entity)

    if peer_same_metrics and len(entities) > 1:
        by_entity: dict[str, set[str]] = {e: set() for e in entities}
        id_meta: dict[str, tuple[str, str]] = {}
        for item in schema.requirements:
            if not item.required or not item.id:
                continue
            key = item.metric or item.topic
            if not key or key not in keys:
                continue
            by_entity.setdefault(item.entity, set()).add(key)
            id_meta[item.id] = (item.entity, key)
        common = set.intersection(*by_entity.values()) if by_entity else set()
        matched = [
            rid
            for rid in matched
            if id_meta.get(rid, ("", ""))[1] in common
        ]
    return list(dict.fromkeys(matched))


def _resolve_required_capabilities(tmpl: ResearchStep) -> list[str]:
    caps = [c for c in (tmpl.required_capabilities or []) if c]
    if not caps and tmpl.capability_id:
        return [tmpl.capability_id]
    return caps


def _align_methods_and_capabilities(
    methods: list[str],
    caps: list[str],
    *,
    capability_id: str | None,
) -> tuple[list[str], list[str]]:
    """对齐 methods/capabilities 长度；不等长时 zip 取最短，不中断主链路。"""
    methods = [m for m in (methods or []) if m]
    caps = [c for c in (caps or []) if c]
    if methods and not caps and capability_id:
        caps = [capability_id] * len(methods)
    if not methods:
        return [], caps
    if not caps:
        return methods, ([capability_id] * len(methods) if capability_id else [])
    n = min(len(methods), len(caps))
    return methods[:n], caps[:n]


def _capability_set_supported(
    cap_plan: CapabilityPlan,
    requirement_ids: list[str],
    required_capabilities: list[str],
    default_capability: str | None,
    registry: CapabilityRegistry,
) -> tuple[str | None, list[str], str]:
    """任一 required capability 不在 registry，或相关 requirement 全 unmatched → unsupported。"""
    caps = list(required_capabilities or [])
    if not caps and default_capability:
        caps = [default_capability]

    for cid in caps:
        if registry.get(cid) is None:
            return None, caps, "unsupported"

    if not requirement_ids:
        primary = default_capability or (caps[0] if caps else None)
        if primary and registry.get(primary):
            return primary, caps, "pending"
        return None, caps, "unsupported"

    asg_by_id = {a.requirement_id: a for a in cap_plan.assignments}
    relevant = [asg_by_id[r] for r in requirement_ids if r in asg_by_id]
    if relevant and all(not a.matched for a in relevant):
        return None, caps, "unsupported"

    primary = default_capability
    if primary and registry.get(primary):
        return primary, caps, "pending"
    for a in relevant:
        if a.matched and a.capability_id:
            return a.capability_id, caps, "pending"
    return (caps[0] if caps else None), caps, "pending"


def _schema_keys(schema: RequirementSchema) -> list[str]:
    keys: list[str] = []
    for item in schema.requirements:
        if not item.required:
            continue
        key = item.metric or item.topic
        if key:
            keys.append(str(key))
    return keys


def _materialize_steps(
    template_steps: list[ResearchStep],
    *,
    schema: RequirementSchema,
    cap_plan: CapabilityPlan,
    reg: CapabilityRegistry,
    peer: bool,
) -> list[ResearchStep]:
    built: list[ResearchStep] = []
    peer_ids = {
        "financial_metrics_matrix",
        "profitability_comparison",
        "valuation_comparison",
    }
    for tmpl in template_steps:
        req_ids = _match_requirement_ids(
            schema,
            tmpl.input_requirements,
            peer_same_metrics=peer and tmpl.id in peer_ids,
        )
        # 定性步：无匹配到 requirement 时仍允许执行（靠 focus 驱动）
        qualitative = str(tmpl.capability_id or "") == "qualitative_topic_research"
        if not req_ids and qualitative:
            req_ids = _match_requirement_ids(
                schema, tmpl.input_requirements, peer_same_metrics=False
            )
        req_caps = _resolve_required_capabilities(tmpl)
        methods, req_caps = _align_methods_and_capabilities(
            list(tmpl.research_methods or []),
            req_caps,
            capability_id=tmpl.capability_id,
        )
        cap_id, req_caps, status = _capability_set_supported(
            cap_plan, req_ids, req_caps, tmpl.capability_id, reg
        )
        if qualitative and status == "unsupported" and tmpl.capability_id and reg.get(
            tmpl.capability_id
        ):
            # 主题 requirement 可能尚未写入 schema；registry 有能力则放行
            cap_id, req_caps, status = tmpl.capability_id, req_caps or [tmpl.capability_id], "pending"
        if status != "unsupported" and tmpl.capability_id and reg.get(tmpl.capability_id):
            cap_id = tmpl.capability_id
        methods, req_caps = _align_methods_and_capabilities(
            methods, req_caps, capability_id=cap_id or tmpl.capability_id
        )
        built.append(
            ResearchStep(
                id=tmpl.id,
                name=tmpl.name,
                objective=tmpl.objective,
                capability_id=cap_id,
                research_methods=methods,
                required_capabilities=req_caps,
                requirement_ids=req_ids,
                input_requirements=list(tmpl.input_requirements),
                output_types=list(tmpl.output_types),
                depends_on=list(tmpl.depends_on),
                completion_criteria=list(tmpl.completion_criteria or []),
                task_type=tmpl.task_type,
                priority=getattr(tmpl, "priority", "must") or "must",
                required=tmpl.required,
                status=status,
            )
        )
    return built


def build_research_procedure(
    framework: ResearchFramework | dict[str, Any] | None,
    requirements: RequirementSchema | dict[str, Any] | None,
    capability_plan: CapabilityPlan | dict[str, Any] | None,
    *,
    registry: CapabilityRegistry | None = None,
    focus_areas: list[str] | None = None,
    compare_entities: list[Any] | None = None,
) -> ResearchProcedure:
    """确定性构建研究流程：默认按 focus 动态拼装，失败再回退题型模板。"""
    fw = _as_framework(framework)
    schema = _as_schema(requirements)
    cap_plan = _as_cap_plan(capability_plan)
    reg = registry or get_default_registry()

    qtype = (
        schema.question_type
        or fw.get("question_type")
        or cap_plan.question_type
        or "financials_analysis"
    )
    research_question = (
        schema.research_question
        or fw.get("research_question")
        or cap_plan.research_question
        or ""
    )
    focus = list(focus_areas or fw.get("focus_areas") or [])
    if not focus:
        for dim in fw.get("dimensions") or []:
            if isinstance(dim, dict) and dim.get("name"):
                focus.append(str(dim["name"]))
    has_peers = bool(compare_entities) or qtype == "peer_comparison" or (
        "peer_comparison" in {str(f).lower() for f in focus}
    )

    composed = compose_steps_from_focus(
        focus_areas=focus,
        framework=fw,
        requirement_keys=_schema_keys(schema),
        has_compare_entities=has_peers,
        question_type=str(qtype or ""),
    )
    template_steps = composed if composed else template_for(qtype)
    peer = has_peers
    built = _materialize_steps(
        template_steps, schema=schema, cap_plan=cap_plan, reg=reg, peer=peer
    )

    order = topological_order(built)
    coverage = []
    for step in built:
        if step.is_must():
            coverage.extend(step.requirement_ids)
    return ResearchProcedure(
        question_type=qtype,
        research_question=research_question,
        steps=built,
        execution_order=order,
        coverage_requirements=list(dict.fromkeys(coverage)),
    )


__all__ = ["build_research_procedure"]
