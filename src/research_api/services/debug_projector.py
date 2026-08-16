"""将 state / TraceRecord 投影 debug 视图。"""

from __future__ import annotations

from typing import Any

from agent_base.tracing.models import TraceRecord


def extract_llm_calls_from_trace(
    record: TraceRecord | dict[str, Any] | None,
) -> list[dict[str, Any]]:
    if record is None:
        return []
    if isinstance(record, TraceRecord):
        data = record.model_dump(mode="json")
    else:
        data = dict(record)
    out: list[dict[str, Any]] = []
    for span in data.get("spans") or []:
        name = str(span.get("name") or "")
        if name != "llm:achat" and not name.startswith("llm:"):
            continue
        meta = dict(span.get("metadata") or {})
        out.append(
            {
                "model": meta.get("model"),
                "model_alias": meta.get("model_alias"),
                "node": meta.get("node"),
                "provider": meta.get("provider"),
                "latency_ms": meta.get("latency_ms")
                if meta.get("latency_ms") is not None
                else span.get("duration_ms"),
                "token_usage": meta.get("token_usage") or meta.get("tokens") or {},
                "status": span.get("status"),
                "error": span.get("error"),
            }
        )
    return out


def extract_data_sources(state: dict[str, Any]) -> list[dict[str, Any]]:
    sources: list[dict[str, Any]] = []
    seen: set[str] = set()
    for ev in state.get("evidence_ledger") or []:
        meta = dict(ev.get("metadata") or {})
        provider = str(meta.get("provider") or ev.get("source") or "unknown")
        url = meta.get("url") or ev.get("url")
        ticker = meta.get("ticker") or (state.get("entity") or {}).get("ticker")
        key = f"{provider}|{url}|{ticker}"
        if key in seen:
            continue
        seen.add(key)
        sources.append(
            {
                "provider": provider,
                "source": ev.get("source"),
                "url": url,
                "ticker": ticker,
                "document": ev.get("document"),
                "evidence_id": ev.get("id"),
            }
        )
    return sources


def project_debug(
    *,
    research_id: str,
    state: dict[str, Any] | None,
    trace_record: TraceRecord | dict[str, Any] | None = None,
    llm_calls: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    state = dict(state or {})
    meta = dict(state.get("metadata") or {})
    calls = list(llm_calls or meta.get("llm_calls") or [])
    if not calls:
        calls = extract_llm_calls_from_trace(trace_record)
    evidence = list(state.get("evidence_ledger") or [])
    calculations = list(state.get("calculations") or [])
    demo_path = bool(meta.get("demo_path"))
    sample_scheme = "sample" + "://"
    sample_adapter = "sample_" + "financial_adapter"
    if not demo_path:
        for ev in evidence:
            source = str(ev.get("source") or "")
            m = dict(ev.get("metadata") or {})
            blob = source + str(m.get("provider") or "") + str(m.get("url") or "")
            if sample_scheme in blob or sample_adapter in blob:
                demo_path = True
                break
            eid = str(ev.get("id") or "")
            if eid.startswith("mt_ar_") or eid.startswith("mt_market_"):
                demo_path = True
                break
    report = dict(state.get("report") or {})
    verification = dict(state.get("verification") or {})
    completeness = dict(meta.get("evidence_completeness") or {})
    return {
        "research_id": research_id,
        "llm_calls": calls,
        "data_sources": extract_data_sources(state),
        "evidence_count": len(evidence),
        "calculations_count": len(calculations),
        "demo_path": demo_path,
        "run_status": state.get("run_status"),
        "trace_id": state.get("trace_id"),
        "report_generator": meta.get("report_generator"),
        "requirement": state.get("requirement") or meta.get("requirement"),
        "coverage": completeness.get("coverage") or {},
        "missing_fields": completeness.get("missing_fields")
        or meta.get("missing_fields")
        or [],
        "peer_matrices": list(state.get("peer_matrices") or []),
        "facts": list(state.get("facts") or [])[:200],
        "fact_conflicts": list(state.get("fact_conflicts") or []),
        "lineage": {
            "claim_count": len(state.get("claims") or []),
            "calculation_count": len(calculations),
            "evidence_count": len(evidence),
            "fact_count": len(state.get("facts") or []),
        },
        "replan": {
            "replan_count": state.get("replan_count") or 0,
            "retry_count": state.get("retry_count") or 0,
            "gate_action": state.get("gate_action"),
            "no_progress": bool(meta.get("coverage_no_progress")),
            "unanswered_aspects": list(state.get("unanswered_aspects") or []),
        },
        "grounding": {
            "degradation_reasons": list(report.get("degradation_reasons") or []),
            "scrub_marker_count": str(report.get("executive_summary") or "").count(
                "[未绑定数字已删除]"
            ),
        },
        "verification": {
            "passed": verification.get("passed"),
            "issues": list(verification.get("issues") or []),
            "warning_codes": list(verification.get("warning_codes") or []),
        },
        "context_metadata": {
            "planner": meta.get("context_planner"),
            "report": meta.get("context_report"),
            "quality_gate": meta.get("context_quality_gate"),
        },
        "answerability": {
            "source": meta.get("answerability_source"),
            "reason": meta.get("answerability_reason"),
        },
    }
