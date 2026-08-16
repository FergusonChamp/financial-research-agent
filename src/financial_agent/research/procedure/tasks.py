"""ResearchProcedure → ResearchTask（受控一步多 method / 定性一 topic 一任务）。"""

from __future__ import annotations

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
from financial_agent.research.procedure.execution_graph import (
    method_capability_pairs,
    step_method_task_id,
    step_task_id,
    task_ids_for_step,
)
from financial_agent.research.procedure.schema import ResearchProcedure, ResearchStep

_TASK_TYPE_MAP: dict[str, TaskType] = {
    "retrieval": TaskType.RETRIEVAL,
    "research": TaskType.RESEARCH,
    "calculation": TaskType.CALCULATION,
    "financial_analysis": TaskType.FINANCIAL_ANALYSIS,
    "valuation": TaskType.VALUATION,
    "analysis": TaskType.ANALYSIS,
}

_TOPIC_KEYS = {
    "competition",
    "industry_change",
    "policy",
    "risk",
    "business_quality",
    "industry",
}

# 检索 filter.topic 归一（industry_change/policy → risk；industry → business_quality）
_TOPIC_FILTER_MAP: dict[str, str] = {
    "industry_change": "risk",
    "policy": "risk",
    "industry": "business_quality",
    "risk": "risk",
    "competition": "competition",
    "business_quality": "business_quality",
}

_TOPIC_GOAL_HINT: dict[str, str] = {
    "risk": "监管处罚与经营风险",
    "policy": "政策与监管变化",
    "industry_change": "行业变化与周期风险",
    "competition": "竞争格局与市场份额",
    "business_quality": "商业模式与业务质量",
    "industry": "行业定位",
}


def _tools_for(task_type: TaskType) -> list[str]:
    spec = CAPABILITIES.get(task_type)
    return sorted(spec.required_tools) if spec else []


def _metrics_and_topics(step: ResearchStep) -> tuple[list[str], list[str]]:
    metrics = [k for k in step.input_requirements if k not in _TOPIC_KEYS]
    topics = [k for k in step.input_requirements if k in _TOPIC_KEYS]
    return metrics, topics


def _normalize_filter_topic(topic: str) -> str:
    t = str(topic or "").strip().lower()
    return _TOPIC_FILTER_MAP.get(t, t or "risk")


def tasks_from_procedure(
    procedure: ResearchProcedure | dict[str, Any],
    *,
    entity: EntityRef,
    period: DateRange | None = None,
    compare_entities: list[EntityRef] | None = None,
    registry: CapabilityRegistry | None = None,
) -> list[ResearchTask]:
    """将步骤展开为 method-aware tasks；定性步按 topic 拆任务。"""
    proc = (
        procedure
        if isinstance(procedure, ResearchProcedure)
        else ResearchProcedure.model_validate(procedure or {})
    )
    reg = registry or get_default_registry()
    period_label = ""
    if isinstance(period, DateRange):
        period_label = period.label or f"{period.start or ''}-{period.end or ''}"
    peers = list(compare_entities or [])

    order = proc.execution_order or [s.id for s in proc.steps]
    by_id = {s.id: s for s in proc.steps}
    tasks: list[ResearchTask] = []

    for sid in order:
        step = by_id.get(sid)
        if step is None:
            continue

        cross_depends: list[str] = []
        for dep in step.depends_on:
            dep_step = by_id.get(dep)
            if dep_step is None:
                continue
            cross_depends.extend(task_ids_for_step(dep_step))

        if step.status == "unsupported" or (
            not step.capability_id and not step.required_capabilities
        ):
            tasks.append(
                ResearchTask(
                    id=step_task_id(step.id),
                    type=TaskType.ANALYSIS,
                    goal=f"步骤 {step.id} 无可用能力，阻塞研究",
                    depends=cross_depends,
                    required_tools=[],
                    metrics=[],
                    completion_criteria=["capability_unavailable"],
                    requirement_ids=list(step.requirement_ids),
                    capability_id=None,
                    executor=None,
                    method="blocked_no_capability",
                    procedure_step_id=step.id,
                    produces=list(step.output_types),
                )
            )
            continue

        pairs = method_capability_pairs(step)
        if not pairs:
            tasks.append(
                ResearchTask(
                    id=step_task_id(step.id),
                    type=TaskType.ANALYSIS,
                    goal=f"步骤 {step.id} 无可用能力，阻塞研究",
                    depends=cross_depends,
                    required_tools=[],
                    metrics=[],
                    completion_criteria=["capability_unavailable"],
                    requirement_ids=list(step.requirement_ids),
                    capability_id=None,
                    executor=None,
                    method="blocked_no_capability",
                    procedure_step_id=step.id,
                    produces=list(step.output_types),
                )
            )
            continue

        metrics, topics = _metrics_and_topics(step)
        qualitative = str(step.capability_id or "") == "qualitative_topic_research"
        # 定性：一 topic 一任务；无 topic 时按步骤推断
        topic_units: list[str | None]
        if qualitative:
            topic_units = list(topics) or (
                ["risk"]
                if "risk" in step.id
                else ["competition"]
                if "competition" in step.id
                else ["business_quality"]
                if "business" in step.id
                else [None]
            )
        else:
            topic_units = [None]

        multi_method = len(pairs) > 1
        multi_topic = qualitative and len(topic_units) > 1
        prev_tid: str | None = None

        for topic in topic_units:
            for method_name, cap_id in pairs:
                if multi_topic and topic:
                    tid = step_method_task_id(step.id, str(topic))
                elif multi_method and method_name:
                    tid = step_method_task_id(step.id, method_name)
                else:
                    tid = step_task_id(step.id)
                # 同 step 多 topic 时避免 method 循环重复 id
                if multi_topic and multi_method and topic and method_name:
                    tid = step_method_task_id(step.id, f"{topic}__{method_name}")

                depends = list(cross_depends)
                if prev_tid and (multi_method or multi_topic):
                    # 同一步内 topic/method 串行，降低检索风暴
                    depends.append(prev_tid)

                cap = reg.get(cap_id) if cap_id else None
                task_type = _TASK_TYPE_MAP.get(
                    (cap.task_type if cap else step.task_type), TaskType.RETRIEVAL
                )
                filters: dict[str, Any] = {
                    "company": entity.name,
                    "ticker": entity.ticker or "",
                    "period": period_label,
                    # research：Tavily / 竞争包等定性证据，勿在下游二次过滤掉
                    "document_type": ["annual_report", "announcement", "research"],
                    "procedure_step": step.id,
                }
                if method_name:
                    filters["research_method"] = method_name
                filter_topic = None
                if topic:
                    filter_topic = _normalize_filter_topic(topic)
                    filters["topic"] = filter_topic
                    filters["source_topic"] = topic
                elif topics:
                    filter_topic = _normalize_filter_topic(topics[0])
                    filters["topic"] = filter_topic
                if peers and "peer" in (cap_id or ""):
                    filters["compare_tickers"] = [p.ticker for p in peers if p.ticker]
                    filters["shared_metrics"] = list(metrics)

                if step.completion_criteria:
                    criteria = list(step.completion_criteria)
                else:
                    criteria = [f"fact_exists:{rid}" for rid in step.requirement_ids[:12]]
                    if not criteria:
                        criteria = [f"step_complete:{step.id}"]
                if topic:
                    criteria = list(criteria) + [f"topic_covered:{topic}"]

                hint = _TOPIC_GOAL_HINT.get(str(topic or ""), "")
                goal = f"{step.objective}（步骤 {step.id}"
                if topic:
                    goal += f"；主题 {topic}"
                    if hint:
                        goal += f"：{hint}"
                elif method_name and multi_method:
                    goal += f"；{method_name}"
                goal += "）"
                tasks.append(
                    ResearchTask(
                        id=tid,
                        type=task_type,
                        goal=goal,
                        depends=depends,
                        required_tools=_tools_for(task_type),
                        metrics=metrics,
                        retrieval_filters=filters,
                        completion_criteria=criteria,
                        requirement_ids=list(step.requirement_ids),
                        capability_id=cap_id or None,
                        executor=cap.executor if cap else None,
                        method=(
                            f"{method_name}:{topic}"
                            if method_name and topic
                            else (method_name or topic or None)
                        ),
                        procedure_step_id=step.id,
                        produces=list(step.output_types),
                    )
                )
                prev_tid = tid
                # 定性按 topic 拆时，每个 topic 只跑一次 method 对（避免笛卡尔积过大）
                if qualitative:
                    break

    return tasks


__all__ = ["tasks_from_procedure"]
