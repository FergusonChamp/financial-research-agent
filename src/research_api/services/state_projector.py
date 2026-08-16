"""将研究运行状态投影为前端 Snapshot 合同。"""

from __future__ import annotations

import json
import re
from typing import Any

from financial_agent.evaluation.metrics import evaluate_research_state

GRAPH_NODES = [
    {"id": "resolve_entity", "label": "Resolve Entity", "span": "resolve_intent_entity"},
    {"id": "planning", "label": "Planning", "span": "resolve_intent_entity"},
    {"id": "retrieval", "label": "Retrieval", "span": "execute_task"},
    {"id": "financial_analysis", "label": "Financial Analysis", "span": "execute_task"},
    {"id": "valuation", "label": "Valuation", "span": "execute_task"},
    {"id": "report", "label": "Report", "span": "generate_report"},
    {"id": "verification", "label": "Verification", "span": "verify_report"},
    {"id": "quality_gate", "label": "Quality Gate", "span": "quality_gate"},
]
GRAPH_EDGES = [
    {"id": f"e{index}", "source": left["id"], "target": right["id"]}
    for index, (left, right) in enumerate(zip(GRAPH_NODES, GRAPH_NODES[1:]), 1)
]
NODE_STATUS_MESSAGE = {
    "resolve_intent_entity": "Resolving intent and building plan...",
    "finalize_direct_answer": "Finalizing direct answer...",
    "select_ready_tasks": "Selecting ready tasks...",
    "execute_task": "Executing research tasks...",
    "merge_task_result": "Merging task results...",
    "generate_report": "Drafting investment report...",
    "verify_report": "Checking citations...",
    "quality_gate": "Evaluating research quality...",
    "save_memory": "Saving research memory...",
}
SECTION_TEMPLATES = [
    {"id": "investment_overview", "title": "Investment Overview", "aliases": ("执行摘要", "投资概览", "overview")},
    {"id": "business_quality", "title": "Business Quality", "aliases": ("业务质量", "证据摘要", "business")},
    {"id": "financial_performance", "title": "Financial Performance", "aliases": ("财务表现", "财务", "financial")},
    {"id": "valuation", "title": "Valuation", "aliases": ("估值分析", "估值", "valuation")},
    {"id": "risk_factors", "title": "Risk Factors", "aliases": ("风险", "限制", "risk")},
    {"id": "conclusion", "title": "Conclusion", "aliases": ("结论", "关键结论", "conclusion")},
]
TYPE_TO_UI = {
    "retrieval": "retrieval",
    "research": "retrieval",
    "calculation": "financial_analysis",
    "financial_analysis": "financial_analysis",
    "analysis": "financial_analysis",
    "valuation": "valuation",
}


def _truncate(value: Any, limit: int = 280) -> str:
    if value is None:
        return ""
    text = (
        json.dumps(value, ensure_ascii=False, default=str)
        if isinstance(value, (dict, list))
        else str(value)
    )
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _task_type(task: dict[str, Any]) -> str:
    value = task.get("type")
    return str(value.value if hasattr(value, "value") else value or "")


def _map_task_status(raw: str | None) -> str:
    status = str(raw or "pending").lower()
    if status in {"succeeded", "success", "ok", "done", "completed"}:
        return "completed"
    if status in {"running", "failed", "skipped"}:
        return status
    if status == "error":
        return "failed"
    return "pending"


def _confidence(
    *,
    evidence: list[dict[str, Any]],
    metrics: dict[str, float],
    run_status: str,
    verification: dict[str, Any] | None,
    report: dict[str, Any] | None,
) -> float:
    if not evidence or run_status == "failed":
        return 0.0
    keys = (
        "task_completion",
        "evidence_coverage",
        "citation_completeness",
        "calculation_link_accuracy",
    )
    values = [float(metrics[key]) for key in keys if key in metrics]
    blended = sum(values) / len(values) * 100 if values else 0.0
    report_confidence = float((report or {}).get("confidence") or 0.0)
    if report_confidence <= 1:
        report_confidence *= 100
    base = report_confidence or blended
    if verification and verification.get("passed") is False:
        base = min(base, 35.0)
    if run_status == "degraded":
        return round(min(base, blended, 45.0), 1)
    return round(min(base, blended) if blended else base, 1)


def _build_evidence(state: dict[str, Any]) -> list[dict[str, Any]]:
    claims = list(state.get("claims") or [])
    calculations = list(state.get("calculations") or [])
    out = []
    for item in state.get("evidence_ledger") or []:
        evidence_id = str(item.get("id") or "")
        metadata = dict(item.get("metadata") or {})
        out.append(
            {
                "id": evidence_id,
                "source": item.get("source") or item.get("document") or "Unknown",
                "document": item.get("document") or "",
                "type": metadata.get("type") or metadata.get("document_type") or metadata.get("doc_type") or "Financial Report",
                "period": item.get("period") or item.get("date") or "",
                "page": item.get("page") if item.get("page") is not None else metadata.get("page"),
                "section": metadata.get("section"),
                "content": item.get("content") or "",
                "score": item.get("score"),
                "url": metadata.get("url") or item.get("url"),
                "topic": metadata.get("topic"),
                "used_by": {
                    "calculation_ids": [
                        str(calc.get("id"))
                        for calc in calculations
                        if evidence_id in list(calc.get("source_evidence_ids") or [])
                    ],
                    "claim_ids": [
                        str(claim.get("id"))
                        for claim in claims
                        if evidence_id in list(claim.get("evidence_ids") or [])
                    ],
                },
            }
        )
    return out


def _build_calculations(state: dict[str, Any]) -> list[dict[str, Any]]:
    claims = list(state.get("claims") or [])
    out = []
    for calc in state.get("calculations") or []:
        calc_id = str(calc.get("id") or "")
        value = calc.get("value")
        out.append(
            {
                "id": calc_id,
                "name": calc.get("metric") or calc_id,
                "metric": calc.get("metric") or "",
                "inputs": [
                    {"label": str(key), "value": val}
                    for key, val in dict(calc.get("inputs") or {}).items()
                ],
                "result": value,
                "unit": calc.get("unit") or "",
                "formula": calc.get("formula") or "",
                "period": calc.get("period"),
                "evidence_ids": list(calc.get("source_evidence_ids") or []),
                "claim_ids": [
                    str(claim.get("id"))
                    for claim in claims
                    if calc_id in list(claim.get("calculation_ids") or [])
                ],
                "trend": "up" if isinstance(value, (int, float)) and value >= 0 else "down",
            }
        )
    return out


def _build_claims(state: dict[str, Any]) -> list[dict[str, Any]]:
    section_by_claim: dict[str, str] = {}
    for section in (state.get("report") or {}).get("sections") or []:
        section_id = str(section.get("id") or section.get("title") or "")
        for claim_id in section.get("claims") or []:
            section_by_claim[str(claim_id)] = section_id
    return [
        {
            "id": str(claim.get("id") or ""),
            "text": claim.get("text") or "",
            "evidence_ids": list(claim.get("evidence_ids") or []),
            "calculation_ids": list(claim.get("calculation_ids") or []),
            "confidence": float(claim.get("confidence") or 0.5),
            "claim_type": claim.get("claim_type") or "text",
            "section_id": section_by_claim.get(str(claim.get("id") or "")),
        }
        for claim in state.get("claims") or []
    ]


def _section_meta(
    section_id: str,
    title: str,
    content: str,
    claim_ids: list[str],
    claims: list[dict[str, Any]],
) -> dict[str, Any]:
    selected = [claim for claim in claims if claim["id"] in claim_ids]
    evidence_ids = {
        evidence_id for claim in selected for evidence_id in claim.get("evidence_ids") or []
    }
    calculation_ids = {
        calc_id for claim in selected for calc_id in claim.get("calculation_ids") or []
    }
    confidences = [float(claim.get("confidence") or 0.5) for claim in selected]
    average = sum(confidences) / len(confidences) if confidences else 0.0
    return {
        "id": section_id,
        "title": title,
        "content": content,
        "claim_ids": [claim["id"] for claim in selected] if selected else claim_ids,
        "confidence": "High" if average >= 0.75 else ("Medium" if average >= 0.5 else "Low"),
        "confidence_score": round(average, 3),
        "evidence_count": len(evidence_ids),
        "calculation_count": len(calculation_ids),
        "evidence_ids": sorted(evidence_ids),
        "calculation_ids": sorted(calculation_ids),
    }


def _build_report(
    state: dict[str, Any], claims: list[dict[str, Any]]
) -> dict[str, Any] | None:
    report = state.get("report")
    if not report:
        return None
    sections = []
    for index, section in enumerate(report.get("sections") or []):
        title = str(section.get("title") or f"Section {index + 1}")
        section_id = str(
            section.get("id")
            or re.sub(r"\W+", "_", title.lower()).strip("_")
            or f"sec_{index}"
        )
        meta = _section_meta(
            section_id,
            title,
            str(section.get("content") or ""),
            [str(item) for item in section.get("claims") or []],
            claims,
        )
        meta.update(
            {
                "kind": section.get("kind"),
                "trends": list(section.get("trends") or []),
                "valuation": list(section.get("valuation") or []),
            }
        )
        sections.append(meta)
    existing_titles = " ".join(section["title"].lower() for section in sections)
    for template in SECTION_TEMPLATES:
        if any(alias.lower() in existing_titles for alias in template["aliases"]):
            continue
        if template["id"] == "risk_factors":
            reasons = list(report.get("degradation_reasons") or []) + list(report.get("limitations") or [])
            if reasons:
                sections.append(
                    _section_meta(
                        template["id"], template["title"],
                        "\n".join(f"- {reason}" for reason in reasons), [], claims
                    )
                )
        elif template["id"] == "investment_overview" and not sections:
            sections.append(
                _section_meta(
                    template["id"], template["title"],
                    str(report.get("executive_summary") or ""),
                    [claim["id"] for claim in claims[:4]], claims
                )
            )
    return {
        "title": report.get("title") or "Research Report",
        "entity": report.get("entity") or "",
        "period": report.get("period"),
        "executive_summary": report.get("executive_summary") or "",
        "sections": sections,
        "limitations": list(report.get("limitations") or []),
        "as_of_date": report.get("as_of_date"),
        "evidence_ids": list(report.get("evidence_ids") or []),
        "calculation_ids": list(report.get("calculation_ids") or []),
        "status": report.get("status") or "complete",
        "degradation_reasons": list(report.get("degradation_reasons") or []),
        "confidence": float(report.get("confidence") or 0.0),
        "confidence_breakdown": report.get("confidence_breakdown"),
        "trends": list(report.get("trends") or []),
        "valuation_comparisons": list(report.get("valuation_comparisons") or []),
    }


def _build_plan(state: dict[str, Any]) -> dict[str, Any]:
    plan = state.get("plan") or {}
    statuses = dict(state.get("task_status") or {})
    tasks = []
    for task in plan.get("tasks") or []:
        task_id = str(task.get("id") or "")
        tasks.append(
            {
                "id": task_id,
                "title": task.get("goal") or task_id,
                "type": _task_type(task),
                "status": _map_task_status(statuses.get(task_id)),
                "depends": list(task.get("depends") or []),
                "metrics": list(task.get("metrics") or []),
                "input_summary": _truncate(
                    {
                        "metrics": task.get("metrics"),
                        "required_tools": task.get("required_tools"),
                        "depends": task.get("depends"),
                    }
                ),
                "output_summary": _truncate(f"status={statuses.get(task_id, 'pending')}"),
            }
        )
    return {
        "entity": plan.get("entity"),
        "ticker": plan.get("ticker"),
        "period": plan.get("period"),
        "tasks": tasks,
        "execution_order": list(plan.get("execution_order") or []),
    }


def _infer_graph_statuses(
    state: dict[str, Any], *, run_status: str
) -> dict[str, str]:
    statuses = {node["id"]: "pending" for node in GRAPH_NODES}
    tasks = list((state.get("plan") or {}).get("tasks") or [])
    task_status = dict(state.get("task_status") or {})
    domain = dict(state.get("node_domain_status") or {})
    statuses.update({key: str(value) for key, value in domain.items() if key in statuses and value})
    for task in tasks:
        stage = TYPE_TO_UI.get(_task_type(task), "retrieval")
        status = _map_task_status(task_status.get(str(task.get("id"))))
        mapped = {"completed": "done", "running": "running", "failed": "failed", "skipped": "skipped"}.get(status)
        if mapped and not (mapped == "skipped" and statuses[stage] in {"done", "failed", "running", "degraded"}):
            statuses[stage] = mapped
    if state.get("entity_error"):
        statuses["resolve_entity"] = "failed"
        for key in statuses:
            if key != "resolve_entity" and statuses[key] == "pending":
                statuses[key] = "degraded" if key == "report" else "skipped"
        statuses["verification"] = statuses["quality_gate"] = "skipped"
    report = state.get("report") or {}
    if report:
        statuses["report"] = "degraded" if report.get("status") == "degraded" else "done"
    if not state.get("entity_error"):
        verification = state.get("verification") or {}
        if verification:
            statuses["verification"] = (
                "degraded" if verification.get("passed") and verification.get("warning_codes")
                else "done" if verification.get("passed") else "failed"
            )
        if domain.get("quality_gate") in {"done", "degraded", "failed", "skipped"}:
            statuses["quality_gate"] = domain["quality_gate"]
        elif state.get("gate_action") is not None:
            statuses["quality_gate"] = (
                "failed" if state.get("gate_action") == "failed" or run_status == "failed"
                else "degraded" if run_status == "degraded" or state.get("gate_action") == "limited_answer"
                else "done" if state.get("gate_action") == "pass" else statuses["quality_gate"]
            )
    if run_status in {"completed", "degraded", "failed"}:
        for stage in ("retrieval", "financial_analysis", "valuation"):
            if statuses[stage] == "pending":
                statuses[stage] = "skipped"
    return statuses


def _build_dynamic_task_dag(
    state: dict[str, Any],
    *,
    run_status: str,
    stage_statuses: dict[str, str],
    node_details: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    tasks = list((state.get("plan") or {}).get("tasks") or [])
    task_status = dict(state.get("task_status") or {})
    details = node_details or {}
    active_stages = {"resolve_entity", "planning", "report", "verification", "quality_gate"}
    active_stages.update(TYPE_TO_UI.get(_task_type(task), "retrieval") for task in tasks)
    overview = [node for node in GRAPH_NODES if node["id"] in active_stages]
    nodes, edges = [], []
    for order, node in enumerate(overview):
        detail = details.get(node["id"]) or details.get(node["span"]) or {}
        nodes.append(
            {
                "id": node["id"],
                "label": f"[Stage] {node['label']}",
                "status": stage_statuses.get(node["id"], "pending"),
                "order": order,
                "kind": "stage",
                "input_summary": detail.get("input_summary", ""),
                "output_summary": detail.get("output_summary", ""),
                "tasks": detail.get("tasks") or [],
            }
        )
        if order:
            edges.append(
                {
                    "id": f"e_stage_{overview[order - 1]['id']}_{node['id']}",
                    "source": overview[order - 1]["id"],
                    "target": node["id"],
                }
            )
    task_ids = {str(task.get("id")) for task in tasks if task.get("id")}
    for task in tasks:
        task_id = str(task.get("id") or "")
        if not task_id:
            continue
        mapped = _map_task_status(task_status.get(task_id))
        ui_status = {"completed": "done", "running": "running", "failed": "failed", "skipped": "skipped"}.get(mapped, "pending")
        if run_status in {"completed", "degraded", "failed"} and ui_status == "pending":
            ui_status = "skipped"
        nodes.append(
            {
                "id": task_id,
                "label": str(task.get("goal") or task_id)[:48],
                "status": ui_status,
                "order": len(nodes),
                "kind": "task",
                "type": _task_type(task),
                "depends": list(task.get("depends") or []),
                "input_summary": _truncate({"metrics": task.get("metrics"), "depends": task.get("depends")}),
                "output_summary": _truncate(f"status={task_status.get(task_id, 'pending')}"),
                "tasks": [],
            }
        )
        dependencies = [str(dep) for dep in task.get("depends") or [] if str(dep) in task_ids]
        if not dependencies:
            edges.append({"id": f"e_plan_{task_id}", "source": "planning", "target": task_id})
        edges.extend(
            {"id": f"e_{dep}_{task_id}", "source": dep, "target": task_id}
            for dep in dependencies
        )
        if ui_status in {"done", "degraded"}:
            edges.append({"id": f"e_{task_id}_report", "source": task_id, "target": "report"})
    return {"nodes": nodes, "edges": edges, "overview_stages": list(active_stages)}


def _build_graph(
    state: dict[str, Any],
    *,
    run_status: str,
    node_details: dict[str, dict[str, Any]] | None = None,
    graph_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if graph_override and graph_override.get("nodes"):
        return {"nodes": list(graph_override["nodes"]), "edges": list(graph_override.get("edges") or GRAPH_EDGES)}
    statuses = _infer_graph_statuses(state, run_status=run_status)
    if (state.get("plan") or {}).get("tasks"):
        return _build_dynamic_task_dag(
            state, run_status=run_status, stage_statuses=statuses, node_details=node_details
        )
    details = node_details or {}
    nodes = []
    for order, node in enumerate(GRAPH_NODES):
        if node["id"] == "valuation" and statuses["valuation"] == "skipped":
            continue
        detail = details.get(node["id"]) or details.get(node["span"]) or {}
        nodes.append(
            {
                "id": node["id"], "label": node["label"], "status": statuses[node["id"]],
                "order": order, "kind": "stage",
                "input_summary": detail.get("input_summary", ""),
                "output_summary": detail.get("output_summary", ""),
                "tasks": detail.get("tasks") or [],
            }
        )
    ids = {node["id"] for node in nodes}
    return {"nodes": nodes, "edges": [edge for edge in GRAPH_EDGES if edge["source"] in ids and edge["target"] in ids]}


def _build_evaluation(
    state: dict[str, Any],
    metrics: dict[str, float] | None,
    *,
    confidence: float,
    run_status: str,
) -> dict[str, Any]:
    values = dict(metrics or evaluate_research_state(state))
    verification = state.get("verification") or {}
    claims = {str(claim.get("id")): claim for claim in state.get("claims") or []}
    failed_cases = [
        {
            "claim_id": issue.get("claim_id"),
            "claim": claims.get(str(issue.get("claim_id") or ""), {}).get("text") or issue.get("message") or "",
            "reason": issue.get("message") or issue.get("code") or "verification_failed",
            "code": issue.get("code"),
            "action": "Retry triggered" if issue.get("retryable") or state.get("gate_action") == "retry" else "Logged",
        }
        for issue in verification.get("issues") or []
    ]
    failed_cases.extend(
        {"claim_id": None, "claim": "", "reason": str(reason), "code": "degradation", "action": "Logged"}
        for reason in (state.get("report") or {}).get("degradation_reasons") or []
    )
    if state.get("entity_error"):
        failed_cases.append(
            {"claim_id": None, "claim": "", "reason": f"entity_error:{state['entity_error']}", "code": "entity_not_found", "action": "Logged"}
        )
    metric_names = (
        "task_completion",
        "evidence_coverage",
        "citation_completeness",
        "calculation_link_accuracy",
        "calculation_value_accuracy",
        "research_correctness_proxy",
        "field_coverage",
        "peer_matrix_completeness",
        "numeric_mismatch_rate",
        "scrub_rate",
        "replan_gain",
        "answerability_precision",
    )
    # mismatch/scrub 为“越低越好”，仍按百分数暴露便于前端统一展示
    return {
        "metrics": {name: round(float(values.get(name, 0)) * 100, 1) for name in metric_names},
        "passed": bool(verification.get("passed")) if verification else None,
        "failed_cases": failed_cases,
        "gate_action": state.get("gate_action"),
        "confidence": confidence,
        "run_status": run_status,
        "degradation_reasons": list((state.get("report") or {}).get("degradation_reasons") or []),
        "missing_fields": list(
            ((state.get("metadata") or {}).get("evidence_completeness") or {}).get(
                "missing_fields"
            )
            or (state.get("metadata") or {}).get("missing_fields")
            or []
        ),
    }


def project_snapshot(
    *,
    research_id: str,
    query: str,
    status: str,
    status_message: str = "",
    state: dict[str, Any] | None = None,
    trace_id: str | None = None,
    metrics: dict[str, float] | None = None,
    timeline: list[dict[str, Any]] | None = None,
    current_node: str | None = None,
    completed_nodes: set[str] | None = None,
    failed_nodes: set[str] | None = None,
    node_details: dict[str, dict[str, Any]] | None = None,
    graph_override: dict[str, Any] | None = None,
    prior_chat_turns: list[dict[str, Any]] | None = None,
    session_id: str | None = None,
) -> dict[str, Any]:
    """将运行态投影为前端唯一 Snapshot 合同。"""
    del current_node, completed_nodes, failed_nodes
    state = dict(state or {})
    run_status = str(state.get("run_status") or status or "running")
    if run_status in {"completed", "degraded", "failed"}:
        status = run_status
    entity = dict(state.get("entity") or {})
    period = dict(state.get("analysis_period") or {})
    plan = state.get("plan") or {}
    period_label = plan.get("period") or period.get("label") or (
        f"{period.get('start')}-{period.get('end')}"
        if period.get("start") or period.get("end") else ""
    )
    metric_values = dict(metrics or {})
    if state and not metric_values:
        try:
            metric_values = evaluate_research_state(state)
        except Exception:  # noqa: BLE001
            metric_values = {}
    evidence = _build_evidence(state)
    calculations = _build_calculations(state)
    claims = _build_claims(state)
    report = _build_report(state, claims)
    plan_dto = _build_plan(state)
    confidence = _confidence(
        evidence=evidence, metrics=metric_values, run_status=status,
        verification=state.get("verification"), report=state.get("report")
    )
    details = dict(node_details or {})
    if plan_dto["tasks"]:
        details.setdefault(
            "planning",
            {
                "input_summary": _truncate({"entity": entity.get("name") or plan.get("entity"), "period": period_label}),
                "output_summary": _truncate(f"{len(plan_dto['tasks'])} tasks planned"),
                "tasks": plan_dto["tasks"],
            },
        )
    graph = _build_graph(
        state, run_status=status, node_details=details, graph_override=graph_override
    )
    company = entity.get("name") or plan.get("entity") or "Unknown"
    summary = {
        "company": company,
        "period": period_label or "N/A",
        "research_status": {"queued": "Queued", "running": "Running", "completed": "Completed", "degraded": "Degraded", "failed": "Failed"}.get(status, status),
        "confidence": confidence,
    }
    turns = [{"role": "user", "kind": "text", "payload": {"text": query}}]
    if status == "running":
        turns.append({"role": "assistant", "kind": "text", "payload": {"text": status_message or "Agent is researching..."}})
    if report and status in {"completed", "degraded", "running"} and state.get("report"):
        turns.extend(
            [
                {"role": "assistant", "kind": "summary", "payload": summary},
                {"role": "assistant", "kind": "report", "payload": report},
            ]
        )
    elif status == "completed" and state.get("final_answer"):
        turns.append({"role": "assistant", "kind": "text", "payload": {"text": state["final_answer"]}})
    elif status == "failed":
        turns.append(
            {"role": "assistant", "kind": "text", "payload": {"text": state.get("entity_error") or state.get("error") or status_message or "Research failed."}}
        )
    return {
        "research_id": research_id,
        "session_id": session_id or state.get("session_id") or "",
        "trace_id": trace_id or state.get("trace_id") or "",
        "status": status,
        "status_message": status_message,
        "query": query,
        "entity": {"ticker": entity.get("ticker") or plan.get("ticker"), "name": None if company == "Unknown" else company, "industry": entity.get("industry")},
        "period": {"start": period.get("start"), "end": period.get("end"), "label": period_label or None},
        "chat": {"turns": list(prior_chat_turns or []) + turns},
        "summary": summary,
        "graph": graph,
        "plan": plan_dto,
        "evidence": evidence,
        "calculations": calculations,
        "claims": claims,
        "peer_matrices": list(state.get("peer_matrices") or []),
        "facts": list(state.get("facts") or [])[:200],
        "requirement": state.get("requirement"),
        "report": report,
        "evaluation": _build_evaluation(state, metric_values, confidence=confidence, run_status=status),
        "memory": ((state.get("context") or {}).get("memory_context") or {}),
        "context": state.get("context") or {},
        "timeline": list(timeline or []),
        "verification": state.get("verification"),
        "task_status": dict(state.get("task_status") or {}),
        "final_answer": state.get("final_answer"),
        "gate_action": state.get("gate_action"),
        "node_details": details,
        "indexes": {
            "claim_to_evidence": {claim["id"]: claim["evidence_ids"] for claim in claims},
            "claim_to_calculation": {claim["id"]: claim["calculation_ids"] for claim in claims},
            "claim_to_section": {claim["id"]: claim.get("section_id") for claim in claims if claim.get("section_id")},
            "evidence_to_claims": {item["id"]: item["used_by"]["claim_ids"] for item in evidence},
            "calculation_to_claims": {calc["id"]: calc["claim_ids"] for calc in calculations},
            "fact_count": len(state.get("facts") or []),
        },
    }
