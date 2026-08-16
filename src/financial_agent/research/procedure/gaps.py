"""Procedure 缺口分类与 method 选择（非独立规划系统）。"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from financial_agent.evidence.schemas import TaskStatus
from financial_agent.research.procedure.execution_graph import (
    method_capability_pairs,
    step_method_task_id,
    step_task_id,
    task_ids_for_step,
)
from financial_agent.research.procedure.schema import ResearchProcedure, ResearchStep

GapType = Literal["data", "method", "capability"]


class ProcedureGap(BaseModel):
    gap_type: GapType
    step_id: str
    method: str | None = None
    capability_id: str | None = None
    metric: str = ""
    reason: str = ""


def _find_step_for_metric(
    procedure: ResearchProcedure,
    metric: str,
    req_hint: str = "",
) -> ResearchStep | None:
    for step in procedure.steps:
        if metric and metric in (step.input_requirements or []):
            return step
        if req_hint and any(
            req_hint in rid or rid.endswith(f".{metric}")
            for rid in (step.requirement_ids or [])
        ):
            return step
    return None


_CALC_METRICS = frozenset(
    {
        "gross_margin",
        "net_margin",
        "margin",
        "roe",
        "roa",
        "debt_ratio",
        "cagr",
        "revenue_growth",
        "earnings_growth",
        "ocf",
        "fcf",
    }
)
_VAL_METRICS = frozenset({"pe", "pb"})


def _retrieval_method(step: ResearchStep) -> tuple[str | None, str | None]:
    """选择 data gap 应追加的 retrieval 类 method。"""
    pairs = method_capability_pairs(step)
    for method, cap_id in pairs:
        if cap_id in {
            "financial_metric_retrieval",
            "qualitative_topic_research",
        } or (method and "collection" in method):
            return method or None, cap_id or None
    if pairs:
        m, c = pairs[0]
        return m or None, c or None
    return None, step.capability_id


def _calc_or_valuation_method(
    step: ResearchStep, metric: str
) -> tuple[str | None, str | None]:
    """派生指标优先走 calculation / valuation method，避免重复纯检索。"""
    pairs = method_capability_pairs(step)
    if metric in _VAL_METRICS or step.task_type == "valuation":
        for method, cap_id in pairs:
            if cap_id == "valuation_snapshot" or (
                method and "valuation" in method
            ):
                return method or None, cap_id or None
        if step.capability_id == "valuation_snapshot":
            return (pairs[0][0] if pairs else None), step.capability_id
    if metric in _CALC_METRICS or step.task_type == "calculation":
        for method, cap_id in pairs:
            if cap_id in {
                "financial_metric_calculation",
                "valuation_snapshot",
            } or (
                method
                and any(
                    k in method
                    for k in ("analysis", "calculation", "growth", "margin")
                )
            ):
                return method or None, cap_id or None
    return None, None


def _method_task_id(step: ResearchStep, method: str | None) -> str:
    pairs = method_capability_pairs(step)
    if len(pairs) <= 1:
        return step_task_id(step.id)
    if method:
        return step_method_task_id(step.id, method)
    return step_task_id(step.id)


def resolve_procedure_gaps(
    procedure: ResearchProcedure | dict[str, Any],
    *,
    missing_fields: list[dict[str, Any]] | None = None,
    task_status: dict[str, str] | None = None,
) -> list[ProcedureGap]:
    """分类 data / method / capability 缺口，按 (step, method) 去重。"""
    proc = (
        procedure
        if isinstance(procedure, ResearchProcedure)
        else ResearchProcedure.model_validate(procedure or {})
    )
    status = dict(task_status or {})
    gaps: list[ProcedureGap] = []
    seen: set[tuple[str, str, str]] = set()

    def _add(gap: ProcedureGap) -> None:
        key = (gap.gap_type, gap.step_id, gap.method or "")
        if key in seen:
            return
        seen.add(key)
        gaps.append(gap)

    # 1) missing_fields → data / explicit method / capability
    for item in missing_fields or []:
        if not isinstance(item, dict):
            continue
        metric = str(item.get("metric") or item.get("topic") or "").strip()
        explicit_type = str(item.get("gap_type") or "").strip().lower()
        explicit_method = str(item.get("method") or "").strip() or None
        ticker_m = str(item.get("ticker") or "").strip()
        req_hint = ""
        if ticker_m and metric:
            req_hint = f"{ticker_m.zfill(6) if ticker_m.isdigit() else ticker_m}.{metric}"

        target = _find_step_for_metric(proc, metric, req_hint)
        if target is None and explicit_method:
            # 允许只指定 method + step_id
            sid = str(item.get("step_id") or "").strip()
            target = next((s for s in proc.steps if s.id == sid), None)
        if target is None:
            continue

        if target.status == "unsupported" or (
            not target.capability_id and not target.required_capabilities
        ):
            _add(
                ProcedureGap(
                    gap_type="capability",
                    step_id=target.id,
                    reason="unsupported_capability",
                    metric=metric,
                )
            )
            continue

        if explicit_type == "method" or explicit_method:
            method = explicit_method
            cap_id = None
            for m, c in method_capability_pairs(target):
                if method and m == method:
                    cap_id = c
                    break
                if method is None:
                    method, cap_id = m or None, c
                    break
            if not method:
                continue
            _add(
                ProcedureGap(
                    gap_type="method",
                    step_id=target.id,
                    method=method,
                    capability_id=cap_id or target.capability_id,
                    metric=metric,
                    reason=str(item.get("reason") or "method_incomplete"),
                )
            )
            continue

        method, cap_id = _calc_or_valuation_method(target, metric)
        gap_type: GapType = "method" if method else "data"
        if method is None:
            method, cap_id = _retrieval_method(target)
            gap_type = "data"
        _add(
            ProcedureGap(
                gap_type=gap_type,
                step_id=target.id,
                method=method,
                capability_id=cap_id or target.capability_id,
                metric=metric,
                reason="missing_field",
            )
        )

    # 2) task_status：同 step 部分 method 成功、部分未完成 → method gap
    if status:
        for step in proc.steps:
            if step.status == "unsupported":
                continue
            pairs = method_capability_pairs(step)
            if len(pairs) <= 1:
                continue
            tids = task_ids_for_step(step)
            succeeded = [
                tid
                for tid in tids
                if status.get(tid) == TaskStatus.SUCCEEDED.value
            ]
            incomplete = [
                tid
                for tid in tids
                if status.get(tid, TaskStatus.PENDING.value)
                not in {
                    TaskStatus.SUCCEEDED.value,
                    TaskStatus.SKIPPED.value,
                }
            ]
            if not succeeded or not incomplete:
                continue
            for tid in incomplete:
                # 反查 method
                method = None
                cap_id = None
                for m, c in pairs:
                    if m and step_method_task_id(step.id, m) == tid:
                        method, cap_id = m, c
                        break
                if not method:
                    continue
                _add(
                    ProcedureGap(
                        gap_type="method",
                        step_id=step.id,
                        method=method,
                        capability_id=cap_id or step.capability_id,
                        reason="method_not_succeeded",
                    )
                )

    # 3) 定性步失败 / uncovered → 按 topic 定向 data gap
    if status:
        topic_keys = {
            "competition",
            "industry_change",
            "policy",
            "risk",
            "business_quality",
            "industry",
        }
        for step in proc.steps:
            if str(step.capability_id or "") != "qualitative_topic_research":
                continue
            for tid in task_ids_for_step(step):
                if status.get(tid) != TaskStatus.FAILED.value:
                    continue
                topic = ""
                prefix = f"proc_{step.id}__"
                if tid.startswith(prefix):
                    topic = tid[len(prefix) :]
                if not topic:
                    req_topics = [
                        k for k in (step.input_requirements or []) if k in topic_keys
                    ]
                    topic = req_topics[0] if req_topics else "risk"
                method, cap_id = _retrieval_method(step)
                _add(
                    ProcedureGap(
                        gap_type="data",
                        step_id=step.id,
                        method=topic or method,
                        capability_id=cap_id or "qualitative_topic_research",
                        metric=topic or "risk",
                        reason="qualitative_topic_uncovered",
                    )
                )

    return gaps


def gap_task_id(step_id: str, method: str | None, replan_index: int) -> str:
    suffix = f"_r{replan_index}"
    if method:
        return f"gap_{step_id}__{method}{suffix}"
    return f"gap_{step_id}{suffix}"


__all__ = [
    "GapType",
    "ProcedureGap",
    "gap_task_id",
    "resolve_procedure_gaps",
]
