"""TraceRecord 转 curated pipeline / timeline / graph（不依赖 Trace schema）。"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from agent_base.tracing.models import TraceRecord

from research_api.services.state_projector import (
    GRAPH_EDGES,
    GRAPH_NODES,
    NODE_STATUS_MESSAGE,
    TYPE_TO_UI,
    _infer_graph_statuses,
    _task_type,
    _truncate,
)

SPAN_TO_UI: dict[str, str] = {
    "resolve_intent_entity": "resolve_entity",
    "finalize_direct_answer": "planning",
    "select_ready_tasks": "planning",
    "generate_report": "report",
    "verify_report": "verification",
    "quality_gate": "quality_gate",
    "save_memory": "quality_gate",
    "tool:company_resolver": "resolve_entity",
    "company_resolver": "resolve_entity",
}

UI_LABELS: dict[str, str] = {n["id"]: n["label"] for n in GRAPH_NODES}


def _parse_ts(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    text = str(value)
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None


def summarize_io(value: Any, limit: int = 240) -> str:
    """截断 input/output，禁止展示完整 CoT。"""
    if value is None:
        return ""
    if isinstance(value, dict):
        safe = {
            k: v
            for k, v in value.items()
            if k
            not in {
                "reasoning",
                "chain_of_thought",
                "cot",
                "thoughts",
                "raw_prompt",
                "messages",
            }
        }
        prefer = [
            "query",
            "entity",
            "plan",
            "current_task_id",
            "gate_action",
            "final_answer",
            "verification",
            "success",
            "metric",
            "value",
            "tool",
            "error",
            "task_id",
            "task_type",
            "status",
            "report_status",
            "gate_action",
            "passed",
        ]
        slim = {k: safe[k] for k in prefer if k in safe}
        if not slim:
            slim = {k: safe[k] for k in list(safe)[:6]}
        return _truncate(slim, limit)
    return _truncate(value, limit)


def _map_execute_ui(
    *,
    span_name: str,
    output: Any,
    state: dict[str, Any],
) -> str | None:
    if span_name.startswith("tool:financial_retrieval") or span_name.startswith(
        "tool:retrieval"
    ):
        return "retrieval"
    if span_name.startswith("tool:financial_calculator"):
        return "financial_analysis"
    if span_name.startswith("tool:financial_data"):
        return "financial_analysis"
    if span_name not in {"execute_task", "merge_task_result"}:
        return SPAN_TO_UI.get(span_name)

    plan_tasks = {
        str(t.get("id")): t for t in ((state.get("plan") or {}).get("tasks") or [])
    }
    task_id = None
    if isinstance(output, dict):
        task_id = output.get("current_task_id") or output.get("task_id")
        if not task_id and isinstance(output.get("metadata"), dict):
            last = output["metadata"].get("last_task_result") or {}
            task_id = last.get("task_id")
    if task_id is None:
        # 从 task_status 中最近非 pending 任务
        for tid, st in (state.get("task_status") or {}).items():
            if st in {"running", "failed", "succeeded", "skipped"}:
                task_id = tid
    task = plan_tasks.get(str(task_id or ""), {})
    if task:
        return TYPE_TO_UI.get(_task_type(task), "retrieval")
    return "retrieval"


def project_trace(
    record: TraceRecord | dict[str, Any],
    *,
    t0: datetime | None = None,
    state: dict[str, Any] | None = None,
    run_status: str = "completed",
) -> dict[str, Any]:
    """raw TraceRecord + 真实 state 转 curated overview / timeline / graph。"""
    if isinstance(record, TraceRecord):
        data = record.model_dump(mode="json")
    else:
        data = dict(record)
    state = dict(state or {})

    spans = list(data.get("spans") or [])
    created = _parse_ts(data.get("created_at"))
    base = t0 or created

    timeline: list[dict[str, Any]] = []
    node_details: dict[str, dict[str, Any]] = {}

    for span in spans:
        name = str(span.get("name") or "unknown")
        start = _parse_ts(span.get("start_time"))
        end = _parse_ts(span.get("end_time"))
        duration = span.get("duration_ms")
        if duration is None and start and end:
            duration = (end - start).total_seconds() * 1000
        t_rel = 0.0
        if base and start:
            t_rel = max(0.0, (start - base).total_seconds())
        status = str(span.get("status") or "ok")
        if status in {"started", "running"}:
            ui_status = "running"
        elif status in {"error", "failed"}:
            ui_status = "failed"
        else:
            ui_status = "done"

        meta = dict(span.get("metadata") or {})
        tool = meta.get("tool") or meta.get("tool_name")
        tokens = meta.get("tokens") or meta.get("token_usage")
        output_summary = summarize_io(span.get("output"))
        input_summary = summarize_io(span.get("input"))

        timeline.append(
            {
                "span_id": span.get("span_id"),
                "name": name,
                "label": NODE_STATUS_MESSAGE.get(name, UI_LABELS.get(name, name)),
                "t_rel": round(t_rel, 2),
                "t_label": f"{int(t_rel // 60):02d}:{int(t_rel % 60):02d}",
                "duration_ms": round(float(duration or 0), 1),
                "status": ui_status,
                "token": tokens,
                "tool": tool,
                "input_summary": input_summary,
                "output_summary": output_summary,
                "error": span.get("error"),
            }
        )

        ui_id = _map_execute_ui(span_name=name, output=span.get("output"), state=state)
        if not ui_id:
            continue
        detail = node_details.setdefault(
            ui_id,
            {
                "input_summary": input_summary,
                "output_summary": output_summary,
                "tasks": [],
                "tools": [],
            },
        )
        if tool:
            detail["tools"].append(str(tool))
        if output_summary:
            detail["output_summary"] = output_summary
        if input_summary:
            detail["input_summary"] = input_summary

    # domain status 覆盖技术 span 成功
    statuses = _infer_graph_statuses(state, run_status=run_status)
    plan_tasks = []
    task_status = dict(state.get("task_status") or {})
    for task in (state.get("plan") or {}).get("tasks") or []:
        tid = str(task.get("id") or "")
        plan_tasks.append(
            {
                "id": tid,
                "title": task.get("goal") or tid,
                "type": _task_type(task),
                "status": task_status.get(tid, "pending"),
                "input_summary": summarize_io(
                    {
                        "metrics": task.get("metrics"),
                        "required_tools": task.get("required_tools"),
                    }
                ),
                "output_summary": f"status={task_status.get(tid, 'pending')}",
            }
        )
    if plan_tasks:
        node_details.setdefault("planning", {})["tasks"] = plan_tasks

    nodes = []
    for i, n in enumerate(GRAPH_NODES):
        detail = node_details.get(n["id"]) or {}
        nodes.append(
            {
                "id": n["id"],
                "label": n["label"],
                "status": statuses[n["id"]],
                "order": i,
                "input_summary": detail.get("input_summary", ""),
                "output_summary": detail.get("output_summary", ""),
                "tasks": detail.get("tasks") or ([] if n["id"] != "planning" else plan_tasks),
            }
        )

    overview = {
        "trace_id": data.get("trace_id"),
        "query": data.get("query"),
        "status": data.get("status"),
        "created_at": data.get("created_at"),
        "span_count": len(spans),
        "error": data.get("error"),
        "metadata": data.get("metadata") or {},
    }
    for span in reversed(spans):
        if span.get("name") == "quality_gate":
            out = span.get("output")
            if isinstance(out, dict) and out.get("final_answer"):
                overview["final_answer"] = out.get("final_answer")
            break

    return {
        "overview": overview,
        "pipeline": {"nodes": nodes},
        "timeline": timeline,
        "node_details": node_details,
        "graph": {"nodes": nodes, "edges": list(GRAPH_EDGES)},
        "raw": data,
    }


def project_graph_and_timeline(
    *,
    state: dict[str, Any],
    trace_record: TraceRecord | dict[str, Any] | None,
    run_status: str,
) -> dict[str, Any]:
    """API / runner 共用：有 TraceRecord 时以其构建 timeline，graph 始终尊重 domain status。"""
    if trace_record is not None:
        return project_trace(
            trace_record, state=state, run_status=run_status
        )
    statuses = _infer_graph_statuses(state, run_status=run_status)
    plan_tasks = []
    task_status = dict(state.get("task_status") or {})
    for task in (state.get("plan") or {}).get("tasks") or []:
        tid = str(task.get("id") or "")
        plan_tasks.append(
            {
                "id": tid,
                "title": task.get("goal") or tid,
                "type": _task_type(task),
                "status": task_status.get(tid, "pending"),
            }
        )
    nodes = []
    for i, n in enumerate(GRAPH_NODES):
        nodes.append(
            {
                "id": n["id"],
                "label": n["label"],
                "status": statuses[n["id"]],
                "order": i,
                "input_summary": "",
                "output_summary": "",
                "tasks": plan_tasks if n["id"] == "planning" else [],
            }
        )
    return {
        "graph": {"nodes": nodes, "edges": list(GRAPH_EDGES)},
        "timeline": [],
        "node_details": {"planning": {"tasks": plan_tasks}} if plan_tasks else {},
    }


def load_trace_file(trace_dir: Path | str, trace_id: str) -> dict[str, Any] | None:
    path = Path(trace_dir) / f"trace_{trace_id}.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    # 校验可解析为 TraceRecord
    try:
        TraceRecord.model_validate(data)
    except Exception:  # noqa: BLE001
        return None
    return data


class TraceRepository:
    """读取落盘 TraceRecord（不修改 JsonFileTraceStorage）。"""

    def __init__(self, directory: Path | str) -> None:
        self.directory = Path(directory)

    def get(self, trace_id: str) -> dict[str, Any] | None:
        return load_trace_file(self.directory, trace_id)
