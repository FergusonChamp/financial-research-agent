"""Procedure 完成度审计（离散状态，无加权分数）。"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from financial_agent.evidence.schemas import TaskStatus
from financial_agent.research.procedure.execution_graph import (
    aggregate_step_task_status,
    effective_method_task_status,
    method_capability_pairs,
    method_for_task_id,
    task_ids_for_step,
)
from financial_agent.research.procedure.schema import ResearchProcedure, ResearchStep
from financial_agent.research.requirements import RequirementSchema

FactKey = tuple[str, str, str]  # ticker, metric, period


class ProcedureCoverage(BaseModel):
    procedure_completion: dict[str, str] = Field(default_factory=dict)
    step_methods: dict[str, dict[str, str]] = Field(default_factory=dict)
    blocked_steps: list[str] = Field(default_factory=list)
    missing_requirements: list[str] = Field(default_factory=list)
    # must 步骤未完成 → 硬缺口（可驱动 replan，但不再单独否决 LLM pass）
    critical_incomplete: bool = False
    # should 步骤未完成 → 软缺口（limitations，不否决 pass）
    soft_incomplete: bool = False
    soft_incomplete_steps: list[str] = Field(default_factory=list)
    must_incomplete_steps: list[str] = Field(default_factory=list)


def _step_is_must(step: ResearchStep) -> bool:
    if hasattr(step, "is_must"):
        return bool(step.is_must())
    priority = str(getattr(step, "priority", None) or "must")
    if priority == "should":
        return False
    return bool(getattr(step, "required", True))


def _fact_keys(facts: list[dict[str, Any]] | None) -> set[FactKey]:
    """(ticker, metric, period)。空 period fact 可通配任意要求期；有期 fact 仅覆盖该期。"""
    keys: set[FactKey] = set()
    for raw in facts or []:
        if not isinstance(raw, dict):
            continue
        ticker = str(raw.get("ticker") or "")
        if ticker.isdigit():
            ticker = ticker.zfill(6)
        metric = str(raw.get("metric") or raw.get("field") or "")
        period = str(raw.get("period") or "")
        if not metric:
            continue
        keys.add((ticker, metric, period))
        keys.add(("", metric, period))
    return keys


# 与 evidence_completeness 对齐的派生依赖（有 raw 即视为可覆盖）
_RAW_DEPENDENCIES: dict[str, tuple[str, ...]] = {
    "revenue_growth": ("revenue",),
    "earnings_growth": ("net_profit",),
    "cagr": ("revenue",),
    "margin": ("net_profit", "revenue"),
    "net_margin": ("net_profit", "revenue"),
    "gross_margin": ("gross_profit", "revenue"),
    "roe": ("net_profit", "equity"),
    "roa": ("net_profit", "total_assets"),
    "debt_ratio": ("total_liabilities", "total_assets"),
    "pe": ("price", "eps"),
    "pb": ("price", "book_value_per_share"),
}
_SNAPSHOT_METRICS = frozenset({"pe", "pb"})


def _fact_present(
    ticker: str, metric: str, period: str, fact_keys: set[FactKey]
) -> bool:
    candidates = [
        (ticker, metric, period),
        ("", metric, period),
        (ticker, metric, ""),
        ("", metric, ""),
    ]
    return any(c in fact_keys for c in candidates)


def _requirement_covered(
    ticker: str,
    metric: str,
    periods: list[str],
    fact_keys: set[FactKey],
) -> bool:
    """每个要求 period 均需有对应 fact；空 period fact 可通配。

    派生指标：直接 metric fact 或 raw 依赖齐备均可。
    PE/PB：任一期间（或空期）有值即覆盖（无历史价序列时不强制逐年）。
    """
    if metric in _SNAPSHOT_METRICS:
        if _fact_present(ticker, metric, "", fact_keys):
            return True
        for period in list(periods) if periods else [""]:
            if _fact_present(ticker, metric, period, fact_keys):
                return True
        deps = _RAW_DEPENDENCIES.get(metric) or ()
        return all(_fact_present(ticker, d, "", fact_keys) for d in deps)

    needed = list(periods) if periods else [""]
    deps = _RAW_DEPENDENCIES.get(metric)
    for period in needed:
        if _fact_present(ticker, metric, period, fact_keys):
            continue
        if deps and all(
            _fact_present(ticker, d, period, fact_keys) for d in deps
        ):
            continue
        return False
    return True


def _method_status_label(task_st: str) -> str:
    if task_st == TaskStatus.SUCCEEDED.value:
        return "completed"
    if task_st == TaskStatus.BLOCKED.value:
        return "blocked"
    if task_st == TaskStatus.FAILED.value:
        return "failed"
    if task_st == TaskStatus.SKIPPED.value:
        return "blocked"
    return "pending"


def _methods_completion_for_step(
    step: ResearchStep,
    task_status: dict[str, str],
) -> dict[str, str]:
    out: dict[str, str] = {}
    pairs = method_capability_pairs(step)
    tids = task_ids_for_step(step)
    if len(pairs) <= 1:
        method = (
            pairs[0][0]
            if pairs
            else (step.research_methods[0] if step.research_methods else "default")
        )
        tid = tids[0] if tids else ""
        st = (
            effective_method_task_status(step, tid, task_status)
            if tid
            else TaskStatus.PENDING.value
        )
        out[method or "default"] = _method_status_label(st)
        return out
    for tid in tids:
        method = method_for_task_id(step, tid) or tid
        st = effective_method_task_status(step, tid, task_status)
        out[method] = _method_status_label(st)
    return out


def _mark_incomplete(
    *,
    step: ResearchStep,
    critical: bool,
    soft: bool,
    must_steps: list[str],
    soft_steps: list[str],
    blocked: list[str] | None = None,
) -> tuple[bool, bool]:
    if _step_is_must(step):
        critical = True
        must_steps.append(step.id)
        if blocked is not None:
            blocked.append(step.id)
    else:
        soft = True
        soft_steps.append(step.id)
    return critical, soft


def audit_procedure_completion(
    procedure: ResearchProcedure | dict[str, Any] | None,
    task_status: dict[str, str] | None = None,
    requirement_schema: RequirementSchema | dict[str, Any] | None = None,
    facts: list[dict[str, Any]] | None = None,
    evidence: list[dict[str, Any] | Any] | None = None,
) -> ProcedureCoverage:
    """按研究步骤判定 completed/partial/blocked/unsupported/pending。"""
    if not procedure:
        return ProcedureCoverage()
    proc = (
        procedure
        if isinstance(procedure, ResearchProcedure)
        else ResearchProcedure.model_validate(procedure or {})
    )
    status = dict(task_status or {})
    schema = (
        requirement_schema
        if isinstance(requirement_schema, RequirementSchema)
        else RequirementSchema.model_validate(
            {
                "question_type": "unknown",
                "research_question": "",
                "requirements": [],
                **dict(requirement_schema or {}),
            }
        )
        if requirement_schema
        else None
    )
    req_by_id = {
        r.id: r for r in (schema.requirements if schema else []) if r.id
    }
    fact_keys = _fact_keys(facts)

    completion: dict[str, str] = {}
    step_methods: dict[str, dict[str, str]] = {}
    blocked: list[str] = []
    missing: list[str] = []
    critical = False
    soft = False
    must_steps: list[str] = []
    soft_steps: list[str] = []

    for step in proc.steps:
        methods_map = _methods_completion_for_step(step, status)
        step_methods[step.id] = methods_map
        agg = aggregate_step_task_status(step, status, fold_gaps=True)

        if step.status == "unsupported" or agg == TaskStatus.BLOCKED.value:
            completion[step.id] = (
                "blocked" if agg == TaskStatus.BLOCKED.value else "unsupported"
            )
            if step.status == "unsupported":
                completion[step.id] = "unsupported"
            critical, soft = _mark_incomplete(
                step=step,
                critical=critical,
                soft=soft,
                must_steps=must_steps,
                soft_steps=soft_steps,
                blocked=blocked,
            )
            continue
        if agg == TaskStatus.FAILED.value:
            completion[step.id] = "failed"
            critical, soft = _mark_incomplete(
                step=step,
                critical=critical,
                soft=soft,
                must_steps=must_steps,
                soft_steps=soft_steps,
                blocked=blocked,
            )
            continue
        if agg == "partial":
            completion[step.id] = "partial"
            critical, soft = _mark_incomplete(
                step=step,
                critical=critical,
                soft=soft,
                must_steps=must_steps,
                soft_steps=soft_steps,
            )
            continue
        if agg != TaskStatus.SUCCEEDED.value:
            completion[step.id] = "pending"
            critical, soft = _mark_incomplete(
                step=step,
                critical=critical,
                soft=soft,
                must_steps=must_steps,
                soft_steps=soft_steps,
            )
            continue

        # 全部 method succeeded（含 gap 闭环）：检查 period-aware 事实 / 定性主题覆盖
        step_missing = []
        for rid in step.requirement_ids:
            item = req_by_id.get(rid)
            if item is None:
                continue
            if item.metric:
                ticker = str(item.entity or "")
                if ticker.isdigit():
                    ticker = ticker.zfill(6)
                periods = list(item.periods or [])
                if not _requirement_covered(ticker, item.metric, periods, fact_keys):
                    step_missing.append(rid)
                    if _step_is_must(step):
                        missing.append(rid)
                continue
            # topic-only requirement：检查 evidence 主题实质
            topic = str(item.topic or "")
            if topic and evidence is not None:
                from financial_agent.research.procedure.topic_coverage import (
                    evidence_covers_topics,
                )

                if not evidence_covers_topics(list(evidence), [topic]):
                    step_missing.append(rid)
                    if _step_is_must(step):
                        missing.append(rid)

        # 定性步即使无 requirement_ids，也要用 step 主题校验 evidence
        qualitative = str(step.capability_id or "") == "qualitative_topic_research"
        topic_gap = False
        if qualitative and evidence is not None and not step_missing:
            from financial_agent.research.procedure.topic_coverage import (
                evidence_covers_topics,
                topics_for_step,
            )

            topics = topics_for_step(
                step_id=step.id,
                input_requirements=list(step.input_requirements or []),
                capability_id=step.capability_id,
            )
            if topics and not evidence_covers_topics(list(evidence), topics):
                topic_gap = True

        methods_incomplete = any(v != "completed" for v in methods_map.values())
        if step_missing or methods_incomplete or topic_gap:
            completion[step.id] = "partial"
            critical, soft = _mark_incomplete(
                step=step,
                critical=critical,
                soft=soft,
                must_steps=must_steps,
                soft_steps=soft_steps,
            )
        else:
            completion[step.id] = "completed"

    return ProcedureCoverage(
        procedure_completion=completion,
        step_methods=step_methods,
        blocked_steps=list(dict.fromkeys(blocked)),
        missing_requirements=list(dict.fromkeys(missing)),
        critical_incomplete=critical,
        soft_incomplete=soft,
        soft_incomplete_steps=list(dict.fromkeys(soft_steps)),
        must_incomplete_steps=list(dict.fromkeys(must_steps)),
    )


def audit_step_methods_completion(
    procedure: ResearchProcedure | dict[str, Any] | None,
    task_status: dict[str, str] | None = None,
    requirement_schema: RequirementSchema | dict[str, Any] | None = None,
    facts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """薄封装：返回 steps → status + methods 映射（复用同一审计）。"""
    cov = audit_procedure_completion(
        procedure,
        task_status=task_status,
        requirement_schema=requirement_schema,
        facts=facts,
    )
    steps_out: dict[str, Any] = {}
    for sid, st in cov.procedure_completion.items():
        entry: dict[str, Any] = {
            "status": st,
            "methods": dict(cov.step_methods.get(sid) or {}),
        }
        if st == "partial":
            entry["missing"] = [
                rid
                for rid in cov.missing_requirements
                if rid.startswith(f"{sid}.") or sid in rid
            ]
        steps_out[sid] = entry
    return {"steps": steps_out}


__all__ = [
    "ProcedureCoverage",
    "audit_procedure_completion",
    "audit_step_methods_completion",
]
