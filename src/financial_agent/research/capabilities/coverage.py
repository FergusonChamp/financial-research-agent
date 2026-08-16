"""Requirement × Capability × Fact 研究完整度。"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from financial_agent.research.capabilities.schema import CapabilityPlan
from financial_agent.research.requirements import RequirementSchema


class RequirementLifecycle(BaseModel):
    requirement_id: str
    status: str
    reason: str = ""
    capability_id: str | None = None
    metric: str | None = None
    topic: str | None = None


class ResearchCompleteness(BaseModel):
    required_requirements: int = 0
    capability_supported: int = 0
    facts_available: int = 0
    coverage_score: float = 0.0
    missing: list[dict[str, Any]] = Field(default_factory=list)
    statuses: list[RequirementLifecycle] = Field(default_factory=list)


def _fact_keys(facts: list[dict[str, Any]] | None) -> set[tuple[str, str]]:
    keys: set[tuple[str, str]] = set()
    for raw in facts or []:
        if not isinstance(raw, dict):
            continue
        ticker = str(raw.get("ticker") or "").zfill(6) if raw.get("ticker") else ""
        metric = str(raw.get("metric") or raw.get("field") or "")
        if metric:
            keys.add((ticker, metric))
            keys.add(("", metric))
    return keys


def audit_research_completeness(
    *,
    schema: RequirementSchema | dict[str, Any] | None = None,
    capability_plan: CapabilityPlan | dict[str, Any] | None = None,
    facts: list[dict[str, Any]] | None = None,
    missing_fields: list[dict[str, Any]] | None = None,
) -> ResearchCompleteness:
    """汇总能力覆盖与事实覆盖。"""
    if isinstance(schema, RequirementSchema):
        parsed = schema
    else:
        raw = dict(schema or {})
        raw.setdefault("question_type", "unknown")
        raw.setdefault("research_question", "")
        raw.setdefault("requirements", [])
        parsed = RequirementSchema.model_validate(raw)
    plan = (
        capability_plan
        if isinstance(capability_plan, CapabilityPlan)
        else CapabilityPlan.model_validate(capability_plan or {})
    )
    asg_by_id = {a.requirement_id: a for a in plan.assignments}
    fact_keys = _fact_keys(facts)
    missing_codes = set()
    for item in missing_fields or []:
        payload = item if isinstance(item, dict) else {}
        ticker = str(payload.get("ticker") or payload.get("entity") or "")
        metric = str(payload.get("metric") or payload.get("topic") or "")
        if ticker and metric:
            missing_codes.add(f"{ticker}.{metric}")
        elif metric:
            missing_codes.add(metric)

    statuses: list[RequirementLifecycle] = []
    missing: list[dict[str, Any]] = []
    required = 0
    supported = 0
    facts_ok = 0

    for item in parsed.requirements:
        if not item.required:
            continue
        required += 1
        req_id = item.id or ""
        asg = asg_by_id.get(req_id)
        metric = item.metric
        topic = item.topic
        ticker = str(item.entity or "")
        ticker_norm = ticker.zfill(6) if ticker.isdigit() else ticker

        if asg is not None and not asg.matched:
            statuses.append(
                RequirementLifecycle(
                    requirement_id=req_id,
                    status="unsupported",
                    reason="no_capability_available",
                    metric=metric,
                    topic=topic,
                )
            )
            missing.append(
                {
                    "requirement": req_id or (metric or topic),
                    "reason": "no_capability_available",
                }
            )
            continue

        supported += 1
        capability_id = (asg.capability_id if asg else item.capability_id) or None
        item_status = str(item.status or "assigned")

        has_fact = False
        if metric:
            has_fact = (ticker_norm, metric) in fact_keys or ("", metric) in fact_keys
            label = f"{ticker_norm}.{metric}" if ticker_norm else metric
            if label in missing_codes or f"{ticker}.{metric}" in missing_codes:
                has_fact = False

        if has_fact or item_status == "fact_available":
            facts_ok += 1
            statuses.append(
                RequirementLifecycle(
                    requirement_id=req_id,
                    status="fact_available",
                    capability_id=capability_id,
                    metric=metric,
                    topic=topic,
                )
            )
        elif item_status in {"executed", "evidence_available"}:
            statuses.append(
                RequirementLifecycle(
                    requirement_id=req_id,
                    status=item_status,
                    reason="awaiting_fact",
                    capability_id=capability_id,
                    metric=metric,
                    topic=topic,
                )
            )
            if metric or topic:
                missing.append(
                    {
                        "requirement": req_id or (metric or topic),
                        "reason": "fact_missing",
                    }
                )
        else:
            statuses.append(
                RequirementLifecycle(
                    requirement_id=req_id,
                    status="assigned",
                    capability_id=capability_id,
                    metric=metric,
                    topic=topic,
                )
            )
            if metric or topic:
                missing.append(
                    {
                        "requirement": req_id or (metric or topic),
                        "reason": "not_yet_available",
                    }
                )

    score = round(facts_ok / required, 4) if required else 1.0
    return ResearchCompleteness(
        required_requirements=required,
        capability_supported=supported,
        facts_available=facts_ok,
        coverage_score=score,
        missing=missing,
        statuses=statuses,
    )


__all__ = [
    "RequirementLifecycle",
    "ResearchCompleteness",
    "audit_research_completeness",
]
