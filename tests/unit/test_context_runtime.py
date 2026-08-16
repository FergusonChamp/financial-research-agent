"""Policy-Driven Context runtime 接入测试。"""

from __future__ import annotations

from financial_agent.context import (
    ContextSource,
    NODE_CONTEXT_POLICIES,
    create_default_context_engine,
)


def test_policies_differ_for_planner_report_verifier():
    engine = create_default_context_engine()
    state = {
        "query": "分析贵州茅台",
        "entity": {"name": "贵州茅台", "ticker": "600519"},
        "analysis_period": {"label": "2021-2024"},
        "intent": {"kind": "single_company_research"},
        "context": {
            "memory_context": {"preferred_metrics": ["cagr"]},
            "tool_context": {"tools": []},
            "retrieval_context": {"rag": []},
            "intent_context": {"original_query": "分析贵州茅台"},
        },
        "plan": {
            "entity": "贵州茅台",
            "period": "2021-2024",
            "tasks": [{"id": "financial_report", "goal": "获取年报"}],
        },
        "current_task_id": "financial_report",
        "evidence_ledger": [
            {
                "id": "e1",
                "source": "s",
                "document": "d",
                "content": "长文档长文档长文档长文档长文档长文档长文档长文档长文档长文档长文档长文档长文档长文档长文档长文档长文档长文档长文档长文档长文档长文档长文档长文档长文档长文档长文档长文档长文档长文档长文档长文档长文档长文档长文档长文档长文档长文档长文档长文档长文档长文档长文档长文档长文档长文档长文档长文档长文档长文档" * 50,
            }
        ],
        "calculations": [{"id": "c1", "metric": "cagr", "value": 0.1}],
        "claims": [
            {
                "id": "cl1",
                "text": "x",
                "evidence_ids": ["e1"],
                "calculation_ids": ["c1"],
            }
        ],
        "report": {
            "title": "t",
            "entity": "贵州茅台",
            "executive_summary": "摘要",
            "sections": [{"title": "回答", "content": "结论"}],
            "claims": [],
            "evidence_ids": ["e1"],
        },
        "verification": {"passed": True, "issues": []},
    }
    source = ContextSource(
        state=state,
        memory={"preferred_metrics": ["cagr"]},
        capabilities=[{"name": "financial_retrieval"}],
    )
    planner = engine.build(NODE_CONTEXT_POLICIES["planner"], source)
    report = engine.build(NODE_CONTEXT_POLICIES["report"], source)
    gate = engine.build(NODE_CONTEXT_POLICIES["quality_gate"], source)

    planner_ids = {item.id for item in planner.items}
    report_ids = {item.id for item in report.items}
    gate_ids = {item.id for item in gate.items}

    assert "capabilities" in planner_ids
    assert "capability_plan" in planner_ids
    assert "research_procedure" in planner_ids
    assert "research_capabilities" in planner_ids
    assert "evidence" not in planner_ids
    assert "research_framework" in planner_ids
    assert "facts" in report_ids
    assert "plan_summary" in report_ids
    assert "candidate_answer" in gate_ids
    assert "verification" in gate_ids
    assert "facts_coverage" in gate_ids
    assert "capability_plan" in gate_ids
    assert "research_procedure" in gate_ids
    assert planner_ids != report_ids != gate_ids
