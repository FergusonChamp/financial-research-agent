"""Policy-Driven Context Engine 合约测试。"""

from __future__ import annotations

import pytest

from financial_agent.context.engine import (
    ContextSource,
    create_default_context_engine,
)
from financial_agent.context.node_policies import NODE_CONTEXT_POLICIES


def _source() -> ContextSource:
    state = {
        "query": "比较贵州茅台与五粮液近三年盈利能力",
        "entity": {"name": "贵州茅台", "ticker": "600519"},
        "compare_entities": [{"name": "五粮液", "ticker": "000858"}],
        "analysis_period": {"start": "2022", "end": "2024", "label": "2022-2024"},
        "intent": {
            "kind": "peer_comparison",
            "focus_areas": ["profitability", "peer_comparison"],
        },
        "context": {
            "intent_context": {
                "research_requirements": {
                    "need_financial_statement": True,
                    "need_competitor_analysis": True,
                },
                "constraints": {
                    "user_preferences": ["关注盈利能力"],
                    "answer_format": "structured_report",
                },
            }
        },
        "plan": {
            "entity": "贵州茅台",
            "period": "2022-2024",
            "tasks": [
                {"id": "r1", "goal": "获取财务数据", "type": "retrieval"},
                {"id": "c1", "goal": "计算利润率", "type": "calculation"},
            ],
        },
        "claims": [
            {
                "id": "cl1",
                "text": "贵州茅台盈利能力较强",
                "evidence_ids": ["e1"],
                "calculation_ids": ["c1"],
            }
        ],
        "evidence_ledger": [
            {
                "id": "e1",
                "source": "annual_report",
                "document": "2024 年报",
                "page": 10,
                "content": "毛利率与净利率数据",
                "metadata": {"url": "https://example.test/report"},
            }
        ],
        "calculations": [
            {
                "id": "c1",
                "metric": "margin",
                "value": 0.52,
                "formula": "profit/revenue",
                "source_evidence_ids": ["e1"],
            }
        ],
        "warnings": ["部分历史数据缺失"],
        "task_status": {"r1": "succeeded", "c1": "succeeded"},
        "report": {
            "title": "比较报告",
            "executive_summary": "贵州茅台盈利能力更强。",
            "sections": [
                {"title": "问题回答", "content": "贵州茅台利润率领先。"}
            ],
            "limitations": ["缺少五粮液分产品数据"],
            "status": "complete",
        },
        "verification": {"passed": True, "issues": [], "warning_codes": []},
    }
    return ContextSource(
        state=state,
        memory={"preferences": ["关注盈利能力"]},
        capabilities=[
            {"name": "financial_retrieval", "description": "检索财务披露"},
            {"name": "financial_calculator", "description": "计算财务指标"},
        ],
    )


@pytest.mark.parametrize(
    ("policy_name", "required_ids", "forbidden_ids"),
    [
        (
            "planner",
            {
                "question",
                "research_framework",
                "requirement_schema",
                "capability_plan",
                "research_procedure",
                "research_capabilities",
                "entity",
                "time_range",
                "capabilities",
            },
            {"evidence", "facts", "calculations", "candidate_answer", "verification"},
        ),
        (
            "report",
            {"question", "plan_summary", "facts", "research_framework", "requirement_schema"},
            {"capabilities", "planning_history", "candidate_answer", "verification"},
        ),
        (
            "quality_gate",
            {
                "question",
                "requirement_schema",
                "capability_plan",
                "research_procedure",
                "facts_coverage",
                "candidate_answer",
                "verification",
            },
            {"plan_summary", "capabilities", "planning_history", "evidence"},
        ),
    ],
)
def test_node_policy_builds_minimal_context(
    policy_name: str,
    required_ids: set[str],
    forbidden_ids: set[str],
) -> None:
    engine = create_default_context_engine()
    result = engine.build(NODE_CONTEXT_POLICIES[policy_name], _source())
    ids = {item.id for item in result.items}

    assert required_ids <= ids
    assert not (forbidden_ids & ids)
    assert result.char_count <= result.budget_chars
    assert "[system:" not in result.serialized.lower()
    assert all(item.type != "system" for item in result.items)


def test_engine_deduplicates_and_reports_optional_drops() -> None:
    engine = create_default_context_engine()
    result = engine.build(NODE_CONTEXT_POLICIES["planner"], _source())

    ids = [item.id for item in result.items]
    assert len(ids) == len(set(ids))
    assert result.budget_chars == 6000


def test_engine_truncates_required_when_budget_tight() -> None:
    engine = create_default_context_engine()
    policy = NODE_CONTEXT_POLICIES["planner"].with_budget(80)

    result = engine.build(policy, _source())
    assert result.char_count <= 80
    # 最高优先 question 应仍保留（可能截断）
    assert any(item.id == "question" for item in result.items)


def test_policy_metadata_traces_actual_consumed_items() -> None:
    engine = create_default_context_engine()
    result = engine.build(NODE_CONTEXT_POLICIES["quality_gate"], _source())
    metadata = result.to_metadata(prompt_version="quality_gate.v1")

    assert metadata["budget_chars"] == 12000
    assert metadata["char_count"] == len(result.serialized)
    assert metadata["prompt_version"] == "quality_gate.v1"
    assert {item["id"] for item in metadata["items"]} == {
        item.id for item in result.items
    }
