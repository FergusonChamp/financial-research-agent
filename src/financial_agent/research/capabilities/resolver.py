"""RequirementSchema → CapabilityPlan 解析。"""

from __future__ import annotations

from typing import Any

from financial_agent.executor.capabilities import (
    VALUATION_METRICS,
    normalize_metric,
)
from financial_agent.research.capabilities.catalog import (
    DERIVED_METRICS,
    RAW_FACT_METRICS,
    SUPPORTED_RESEARCH_TOPICS,
)
from financial_agent.research.capabilities.registry import (
    CapabilityRegistry,
    get_default_registry,
)
from financial_agent.research.capabilities.schema import (
    CapabilityAssignment,
    CapabilityPlan,
)
from financial_agent.research.requirements import (
    RequirementItem,
    RequirementSchema,
    infer_requirement_type,
)


def _ensure_item_ids(schema: RequirementSchema) -> RequirementSchema:
    from financial_agent.research.requirements import ensure_requirement_ids

    return ensure_requirement_ids(schema)


def resolve_capability_plan(
    schema: RequirementSchema | dict[str, Any],
    *,
    registry: CapabilityRegistry | None = None,
    annotate: bool = True,
) -> tuple[CapabilityPlan, RequirementSchema]:
    """匹配能力并可选回写 RequirementItem.capability_id/status。"""
    parsed = (
        schema
        if isinstance(schema, RequirementSchema)
        else RequirementSchema.model_validate(schema or {})
    )
    parsed = _ensure_item_ids(parsed)
    reg = registry or get_default_registry()
    entities = {item.entity for item in parsed.requirements if item.entity}
    multi_entity = len(entities) > 1
    assignments: list[CapabilityAssignment] = []
    updated: list[RequirementItem] = []

    for item in parsed.requirements:
        req_type = item.requirement_type or infer_requirement_type(item)
        metric = normalize_metric(item.metric) if item.metric else None
        topic = str(item.topic or "").strip() or None
        req_id = item.id or ""

        cap = None
        reason = ""
        if topic and not metric:
            if topic not in SUPPORTED_RESEARCH_TOPICS:
                reason = "no_capability_available"
            else:
                cap = reg.find_for_topic(topic)
                reason = "topic_matched" if cap else "no_capability_available"
        elif metric:
            # 估值优先
            if metric in VALUATION_METRICS or req_type == "valuation_metric":
                cap = reg.find_for_metric(
                    metric, requirement_type="valuation_metric"
                ) or reg.get("valuation_snapshot")
                reason = "valuation_matched" if cap else "no_capability_available"
            elif multi_entity and req_type in {
                "peer_metric",
                "financial_metric",
                "derived_metric",
            }:
                cap = reg.find_for_metric(
                    metric, requirement_type="peer_metric", prefer_peer=True
                ) or reg.find_for_metric(metric, requirement_type=req_type)
                reason = "peer_matched" if cap else "no_capability_available"
            elif req_type == "derived_metric" or metric in DERIVED_METRICS:
                cap = reg.find_for_metric(
                    metric, requirement_type="derived_metric"
                ) or reg.get("financial_metric_calculation")
                if cap and metric not in cap.supported_metrics:
                    cap = None
                reason = "derived_matched" if cap else "no_capability_available"
            elif metric in RAW_FACT_METRICS or req_type == "financial_metric":
                cap = reg.find_for_metric(
                    metric, requirement_type="financial_metric"
                ) or reg.get("financial_metric_retrieval")
                if cap and metric not in cap.supported_metrics:
                    cap = None
                reason = "raw_matched" if cap else "no_capability_available"
            else:
                # 尝试任意 metric 匹配
                cap = reg.find_for_metric(metric)
                reason = "metric_matched" if cap else "no_capability_available"
        elif item.evidence_type:
            # 仅有证据类型：走定性检索
            cap = reg.get("qualitative_topic_research")
            reason = "evidence_type_fallback" if cap else "no_capability_available"
        else:
            reason = "empty_requirement"

        matched = cap is not None
        status = "assigned" if matched else "unsupported"
        assignment = CapabilityAssignment(
            requirement_id=req_id,
            capability_id=cap.id if cap else None,
            executor=cap.executor if cap else None,
            task_type=cap.task_type if cap else None,
            matched=matched,
            reason=reason,
            status=status,
            entity=item.entity,
            metric=metric,
            topic=topic,
            required=bool(item.required),
        )
        assignments.append(assignment)

        if annotate:
            updated.append(
                item.model_copy(
                    update={
                        "requirement_type": req_type,
                        "capability_id": assignment.capability_id,
                        "executor": assignment.executor,
                        "status": status if item.required or matched else item.status,
                    }
                )
            )
        else:
            updated.append(item)

    required_assignments = [a for a in assignments if a.required]
    matched_required = sum(1 for a in required_assignments if a.matched)
    total_required = len(required_assignments) or 1
    blocked = [
        a.requirement_id
        for a in required_assignments
        if not a.matched and a.requirement_id
    ]
    plan = CapabilityPlan(
        question_type=parsed.question_type,
        research_question=parsed.research_question,
        assignments=assignments,
        blocked_requirements=blocked,
        coverage_score=round(matched_required / total_required, 4),
    )
    annotated = parsed.model_copy(update={"requirements": updated})
    return plan, annotated


__all__ = ["resolve_capability_plan"]
