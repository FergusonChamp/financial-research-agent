"""state_projector / trace_projector 冒烟测试。"""

from __future__ import annotations

from research_api.services.state_projector import project_snapshot
from research_api.services.trace_projector import project_trace, summarize_io


def test_project_snapshot_basic() -> None:
    state = {
        "entity": {"name": "贵州茅台", "ticker": "600519.SH", "industry": "白酒"},
        "analysis_period": {"start": "2021", "end": "2024", "label": "2021-2024"},
        "plan": {
            "entity": "贵州茅台",
            "ticker": "600519.SH",
            "period": "2021-2024",
            "tasks": [
                {
                    "id": "t1",
                    "type": "retrieval",
                    "goal": "Collect annual reports",
                    "metrics": [],
                    "required_tools": ["financial_retriever"],
                    "depends": [],
                }
            ],
            "execution_order": ["t1"],
        },
        "task_status": {"t1": "succeeded"},
        "evidence_ledger": [
            {
                "id": "e1",
                "source": "贵州茅台2024年报",
                "document": "年报",
                "period": "2024",
                "content": "营业收入 1769亿元",
                "metadata": {"type": "Financial Report"},
            }
        ],
        "calculations": [
            {
                "id": "c1",
                "metric": "Revenue CAGR",
                "inputs": {"2021": 1094, "2024": 1769},
                "formula": "(1769/1094)^(1/3)-1",
                "value": 0.174,
                "unit": "%",
                "source_evidence_ids": ["e1"],
            }
        ],
        "claims": [
            {
                "id": "cl1",
                "text": "盈利能力持续提升",
                "evidence_ids": ["e1"],
                "calculation_ids": ["c1"],
                "confidence": 0.87,
                "claim_type": "numeric",
            }
        ],
        "report": {
            "title": "贵州茅台 投资研究摘要",
            "entity": "贵州茅台",
            "period": "2021-2024",
            "executive_summary": "收入稳健增长",
            "sections": [
                {
                    "title": "财务表现",
                    "content": "营收 CAGR 17.4%",
                    "claims": ["cl1"],
                }
            ],
            "limitations": [],
            "evidence_ids": ["e1"],
            "calculation_ids": ["c1"],
        },
        "verification": {"passed": True, "issues": []},
        "final_answer": "ok",
        "node_domain_status": {
            "resolve_entity": "done",
            "planning": "done",
            "retrieval": "done",
            "report": "done",
            "verification": "done",
            "quality_gate": "done",
        },
        "run_status": "completed",
        "gate_action": "pass",
    }
    snap = project_snapshot(
        research_id="r1",
        query="分析贵州茅台未来投资价值",
        status="completed",
        status_message="Research completed",
        state=state,
        trace_id="t-1",
    )
    assert snap["entity"]["ticker"] == "600519.SH"
    assert snap["summary"]["company"] == "贵州茅台"
    assert len(snap["evidence"]) == 1
    assert snap["evidence"][0]["used_by"]["claim_ids"] == ["cl1"]
    assert snap["calculations"][0]["formula"]
    assert snap["report"] is not None
    assert any(
        s["id"] == "financial_performance" or "财务" in str(s.get("title") or "")
        for s in snap["report"]["sections"]
    )
    assert "task_completion" in snap["evaluation"]["metrics"]
    assert snap["indexes"]["claim_to_evidence"]["cl1"] == ["e1"]
    # Phase1：DAG 不含 load_memory
    node_ids = {n["id"] for n in snap["graph"]["nodes"]}
    assert "load_memory" not in node_ids
    assert "resolve_entity" in node_ids
    assert "planning" in node_ids


def test_summarize_io_strips_cot() -> None:
    text = summarize_io(
        {
            "reasoning": "secret chain-of-thought",
            "query": "茅台估值分析",
        }
    )
    assert "secret" not in text
    assert "茅台" in text


def test_project_trace_timeline() -> None:
    curated = project_trace(
        {
            "trace_id": "abc",
            "query": "q",
            "status": "ok",
            "created_at": "2026-01-01T00:00:00+00:00",
            "spans": [
                {
                    "span_id": "s1",
                    "name": "resolve_intent_entity",
                    "start_time": "2026-01-01T00:00:03+00:00",
                    "end_time": "2026-01-01T00:00:04+00:00",
                    "duration_ms": 1000,
                    "input": {"query": "q"},
                    "output": {"plan": {"tasks": []}},
                    "status": "ok",
                    "metadata": {},
                }
            ],
            "metadata": {},
        }
    )
    assert curated["timeline"][0]["t_label"]
    assert curated["pipeline"]["nodes"]
