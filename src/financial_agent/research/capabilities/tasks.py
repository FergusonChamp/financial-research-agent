"""CapabilityPlan → ResearchTask 确定性转换。"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from financial_agent.evidence.schemas import (
    DateRange,
    EntityRef,
    ResearchTask,
    TaskType,
)
from financial_agent.executor.capabilities import CAPABILITIES
from financial_agent.research.capabilities.registry import (
    CapabilityRegistry,
    get_default_registry,
)
from financial_agent.research.capabilities.schema import CapabilityPlan
from financial_agent.research.requirements import RequirementSchema


_TASK_TYPE_MAP: dict[str, TaskType] = {
    "retrieval": TaskType.RETRIEVAL,
    "research": TaskType.RESEARCH,
    "calculation": TaskType.CALCULATION,
    "financial_analysis": TaskType.FINANCIAL_ANALYSIS,
    "valuation": TaskType.VALUATION,
    "analysis": TaskType.ANALYSIS,
}


def _tools_for(task_type: TaskType) -> list[str]:
    spec = CAPABILITIES.get(task_type)
    if spec is None:
        return []
    return sorted(spec.required_tools)


def tasks_from_capability_plan(
    capability_plan: CapabilityPlan | dict[str, Any],
    *,
    entity: EntityRef,
    period: DateRange | None = None,
    schema: RequirementSchema | dict[str, Any] | None = None,
    registry: CapabilityRegistry | None = None,
    compare_entities: list[EntityRef] | None = None,
) -> list[ResearchTask]:
    """按 (capability_id, entity) 聚合为可执行任务。"""
    plan = (
        capability_plan
        if isinstance(capability_plan, CapabilityPlan)
        else CapabilityPlan.model_validate(capability_plan or {})
    )
    reg = registry or get_default_registry()
    period_label = ""
    if isinstance(period, DateRange):
        period_label = period.label or f"{period.start or ''}-{period.end or ''}"
    elif isinstance(period, dict):
        period_label = str(period.get("label") or "")

    # requirement_id → item 辅助
    items_by_id: dict[str, Any] = {}
    if schema is not None:
        parsed = (
            schema
            if isinstance(schema, RequirementSchema)
            else RequirementSchema.model_validate(schema or {})
        )
        for item in parsed.requirements:
            if item.id:
                items_by_id[item.id] = item

    groups: dict[tuple[str, str], list] = defaultdict(list)
    blocked_groups: dict[str, list] = defaultdict(list)

    for asg in plan.assignments:
        if not asg.required:
            continue
        if not asg.matched or not asg.capability_id:
            blocked_groups[asg.entity or entity.name].append(asg)
            continue
        key = (asg.capability_id, asg.entity or entity.name or "")
        groups[key].append(asg)

    tasks: list[ResearchTask] = []
    retrieval_ids: list[str] = []
    calc_ids: list[str] = []

    # 稳定顺序：retrieval → research → calculation → valuation → analysis
    order_rank = {
        "retrieval": 0,
        "research": 1,
        "calculation": 2,
        "valuation": 3,
        "analysis": 4,
    }
    sorted_keys = sorted(
        groups.keys(),
        key=lambda k: (
            order_rank.get(
                (reg.get(k[0]).task_type if reg.get(k[0]) else "analysis"),
                9,
            ),
            k[0],
            k[1],
        ),
    )

    # 若仅有计算/估值而无检索：补一条原料检索，避免计算无 Evidence/Fact
    has_retrieval = any(
        (reg.get(cid) and reg.get(cid).task_type in {"retrieval", "research"})
        for cid, _ in sorted_keys
    )
    has_calc = any(
        (reg.get(cid) and reg.get(cid).task_type in {"calculation", "valuation"})
        for cid, _ in sorted_keys
    )
    if has_calc and not has_retrieval:
        seed_entity = entity.ticker or entity.name or "main"
        seed_metrics = sorted(
            {
                a.metric
                for rows in groups.values()
                for a in rows
                if a.metric
            }
        )
        precursor = ResearchTask(
            id=f"cap_financialmetricretrie_{''.join(ch for ch in str(seed_entity) if ch.isalnum())[:8] or 'main'}",
            type=TaskType.RETRIEVAL,
            goal=f"检索 {entity.name or seed_entity} 财务原料以支撑后续计算",
            depends=[],
            required_tools=_tools_for(TaskType.RETRIEVAL),
            metrics=seed_metrics[:8],
            retrieval_filters={
                "company": entity.name,
                "ticker": entity.ticker or "",
                "period": period_label,
                "document_type": ["annual_report", "announcement"],
            },
            completion_criteria=["evidence_available"],
            requirement_ids=[],
            capability_id="financial_metric_retrieval",
            executor="research",
        )
        tasks.append(precursor)
        retrieval_ids.append(precursor.id)

    for capability_id, ent_key in sorted_keys:
        cap = reg.get(capability_id)
        if cap is None:
            continue
        rows = groups[(capability_id, ent_key)]
        metrics = sorted({r.metric for r in rows if r.metric})
        topics = sorted({r.topic for r in rows if r.topic})
        req_ids = [r.requirement_id for r in rows if r.requirement_id]
        task_type = _TASK_TYPE_MAP.get(cap.task_type, TaskType.RETRIEVAL)
        slug = capability_id.replace("_", "")[:18]
        ent_slug = "".join(ch for ch in ent_key if ch.isalnum())[:8] or "main"
        task_id = f"cap_{slug}_{ent_slug}"
        # 去重 task id
        if any(t.id == task_id for t in tasks):
            task_id = f"{task_id}_{len(tasks)}"

        filters: dict[str, Any] = {
            "company": (
                items_by_id.get(req_ids[0]).company
                if req_ids and items_by_id.get(req_ids[0])
                else (
                    ent_key
                    if not str(ent_key).isdigit()
                    else entity.name
                )
            ),
            "ticker": ent_key if str(ent_key).isdigit() else (entity.ticker or ""),
            "period": period_label,
        }
        if topics:
            filters["topic"] = topics[0]
        if capability_id == "peer_financial_comparison" and compare_entities:
            filters["compare_tickers"] = [
                e.ticker for e in compare_entities if e.ticker
            ]

        depends: list[str] = []
        if task_type in {TaskType.CALCULATION, TaskType.FINANCIAL_ANALYSIS} and retrieval_ids:
            depends = [retrieval_ids[0]]
        if task_type == TaskType.VALUATION and (calc_ids or retrieval_ids):
            depends = [*(calc_ids[:1] or retrieval_ids[:1])]

        criteria = [f"fact_exists:{rid}" for rid in req_ids[:12]]
        if topics:
            criteria.extend([f"topic_covered:{t}" for t in topics])

        label = filters.get("company") or ent_key
        goal_bits = []
        if metrics:
            goal_bits.append("指标 " + ",".join(metrics[:6]))
        if topics:
            goal_bits.append("主题 " + ",".join(topics[:4]))
        goal = f"按能力 {capability_id} 完成 {label} 的 {'; '.join(goal_bits) or '研究需求'}"

        task = ResearchTask(
            id=task_id,
            type=task_type,
            goal=goal,
            depends=depends,
            required_tools=_tools_for(task_type),
            metrics=metrics,
            retrieval_filters=filters,
            completion_criteria=criteria or [f"capability:{capability_id}"],
            requirement_ids=req_ids,
            capability_id=capability_id,
            executor=cap.executor,
        )
        tasks.append(task)
        if task_type in {TaskType.RETRIEVAL, TaskType.RESEARCH}:
            retrieval_ids.append(task_id)
        if task_type in {TaskType.CALCULATION, TaskType.FINANCIAL_ANALYSIS}:
            calc_ids.append(task_id)

    # blocked：显式 blocked 任务，禁止伪装 succeeded
    for ent_key, rows in blocked_groups.items():
        req_ids = [r.requirement_id for r in rows if r.requirement_id]
        if not req_ids:
            continue
        missing = sorted(
            {
                (r.metric or r.topic or r.requirement_id)
                for r in rows
                if r.metric or r.topic or r.requirement_id
            }
        )
        task_id = f"cap_blocked_{''.join(ch for ch in ent_key if ch.isalnum())[:8] or 'x'}"
        if any(t.id == task_id for t in tasks):
            task_id = f"{task_id}_{len(tasks)}"
        tasks.append(
            ResearchTask(
                id=task_id,
                type=TaskType.ANALYSIS,
                goal=f"能力不可用，阻塞需求: {', '.join(missing[:8])}",
                depends=[],
                required_tools=[],
                metrics=[],
                completion_criteria=["capability_unavailable"],
                requirement_ids=req_ids,
                capability_id=None,
                executor=None,
                method="blocked_no_capability",
            )
        )
    return tasks


__all__ = ["tasks_from_capability_plan"]
