"""integration：runner 为唯一执行入口；snapshot/trace 合同一致。"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from research_api.services import research_service as rs_mod
from research_api.services.state_projector import project_snapshot
from research_api.services.trace_projector import project_graph_and_timeline


def test_research_service_source_only_calls_runner() -> None:
    path = Path(rs_mod.__file__)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    constructed: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            name = None
            if isinstance(func, ast.Name):
                name = func.id
            elif isinstance(func, ast.Attribute):
                name = func.attr
            if name in {"FinancialResearchAgent", "FakeModelRouter", "StructuredPlanner"}:
                constructed.append(name)
    assert not constructed
    text = path.read_text(encoding="utf-8")
    assert "await run_research(" in text or "run_research(" in text


def test_snapshot_and_trace_share_domain_statuses() -> None:
    state = {
        "entity": {"name": "招商银行", "ticker": "600036"},
        "plan": {
            "entity": "招商银行",
            "ticker": "600036",
            "period": "2021-2024",
            "tasks": [
                {"id": "financial_report", "type": "retrieval", "goal": "r", "depends": []},
                {
                    "id": "financial_metrics",
                    "type": "financial_analysis",
                    "goal": "f",
                    "depends": ["financial_report"],
                },
                {
                    "id": "valuation",
                    "type": "valuation",
                    "goal": "v",
                    "depends": ["financial_metrics"],
                },
            ],
        },
        "task_status": {
            "financial_report": "succeeded",
            "financial_metrics": "succeeded",
            "valuation": "succeeded",
        },
        "node_domain_status": {
            "resolve_entity": "done",
            "planning": "done",
            "retrieval": "done",
            "financial_analysis": "done",
            "valuation": "done",
            "report": "done",
            "verification": "done",
            "quality_gate": "done",
        },
        "evidence_ledger": [
            {
                "id": "e1",
                "source": "akshare",
                "document": "财务摘要",
                "content": "营收",
                "metadata": {"url": "https://example.com/x"},
            }
        ],
        "calculations": [
            {
                "id": "c1",
                "metric": "cagr",
                "formula": "x",
                "value": 0.1,
                "unit": "%",
                "source_evidence_ids": ["e1"],
            }
        ],
        "claims": [
            {
                "id": "cl1",
                "text": "增长",
                "evidence_ids": ["e1"],
                "calculation_ids": ["c1"],
                "claim_type": "numeric",
                "confidence": 0.8,
            }
        ],
        "report": {
            "title": "t",
            "entity": "招商银行",
            "executive_summary": "ok",
            "sections": [],
            "status": "complete",
            "confidence": 0.8,
            "evidence_ids": ["e1"],
            "calculation_ids": ["c1"],
        },
        "verification": {"passed": True, "issues": []},
        "gate_action": "pass",
        "run_status": "completed",
    }
    curated = project_graph_and_timeline(
        state=state,
        trace_record={
            "trace_id": "tr",
            "query": "q",
            "status": "ok",
            "created_at": "2026-01-01T00:00:00+00:00",
            "spans": [
                {
                    "span_id": "1",
                    "name": "resolve_intent_entity",
                    "start_time": "2026-01-01T00:00:01+00:00",
                    "end_time": "2026-01-01T00:00:02+00:00",
                    "duration_ms": 10,
                    "status": "ok",
                    "input": {},
                    "output": {},
                    "metadata": {},
                }
            ],
            "metadata": {},
        },
        run_status="completed",
    )
    snap = project_snapshot(
        research_id="r",
        query="分析招商银行",
        status="completed",
        status_message="ok",
        state=state,
        timeline=curated["timeline"],
        graph_override=curated["graph"],
        node_details=curated.get("node_details"),
    )
    assert snap["evidence"][0]["id"] == "e1"
    assert snap["calculations"][0]["evidence_ids"] == ["e1"]
    assert snap["graph"]["nodes"]
    assert snap["timeline"]
    g_status = {n["id"]: n["status"] for n in snap["graph"]["nodes"]}
    assert g_status["retrieval"] == "done"
    assert g_status["valuation"] == "done"


@pytest.mark.asyncio
async def test_research_service_progress_uses_runner(monkeypatch, tmp_path):
    from agent_base.tracing.models import TraceRecord
    from financial_agent.runner import ResearchRunResult
    from research_api.services.research_service import ResearchService
    from research_api.store.run_store import RunStore

    calls: list[str] = []

    async def fake_run_research(query, **kwargs):
        calls.append(query)
        sink = kwargs.get("progress_sink")
        state = {
            "query": query,
            "entity": {"name": "贵州茅台", "ticker": "600519"},
            "plan": {"entity": "贵州茅台", "tasks": []},
            "task_status": {},
            "node_domain_status": {"resolve_entity": "done", "planning": "done"},
            "evidence_ledger": [],
            "calculations": [],
            "claims": [],
            "report": {
                "title": "d",
                "entity": "贵州茅台",
                "executive_summary": "degraded",
                "sections": [],
                "status": "degraded",
                "confidence": 0.0,
                "degradation_reasons": ["no_evidence"],
            },
            "verification": {
                "passed": False,
                "issues": [{"code": "no_evidence", "message": "empty"}],
            },
            "gate_action": "failed",
            "run_status": "degraded",
            "final_answer": "degraded",
            "trace_id": "trace-test-1",
        }
        if sink:
            sink({"type": "node_end", "node": "generate_report", "state": state})
        record = TraceRecord(
            trace_id="trace-test-1",
            query=query,
            status="ok",
            spans=[],
        )
        path = tmp_path / "trace_trace-test-1.json"
        path.write_text(record.model_dump_json(), encoding="utf-8")
        return ResearchRunResult(
            success=True,
            status="degraded",
            state=state,
            metrics={"task_completion": 0.0},
            trace_record=record,
            trace_path=path,
            error=None,
        )

    monkeypatch.setattr(rs_mod, "run_research", fake_run_research)
    store = RunStore()
    service = ResearchService(store=store, trace_dir=tmp_path)
    started = await service.start_research("分析贵州茅台")
    import asyncio

    rec = None
    for _ in range(100):
        await asyncio.sleep(0.05)
        rec = store.get(started["research_id"])
        assert rec is not None
        if rec.status in {"completed", "degraded", "failed"}:
            break
    assert rec is not None
    assert calls, "run_research 应被调用"
    assert rec.error is None or rec.status != "running", rec.error
    assert rec.status == "degraded", (rec.status, rec.status_message, rec.error)
    assert rec.snapshot["status"] == "degraded"
    assert rec.snapshot["summary"]["confidence"] == 0.0
    # 不应自行组装 Agent
    assert "FinancialResearchAgent" not in Path(rs_mod.__file__).read_text(encoding="utf-8")
