"""问题驱动规划 / 检索 / 可回答的单元测试。"""

from __future__ import annotations

from financial_agent.evidence.schemas import DateRange, EntityRef
from financial_agent.planner.intent import build_search_query, infer_focus_areas
from financial_agent.planner.planner import StructuredPlanner
from financial_agent.verification.answerability import assess_answerability
from financial_agent.verification.quality_gate import decide_quality_gate
from financial_agent.evidence.schemas import VerificationResult


_TOOLS = {
    "financial_retrieval",
    "financial_calculator",
    "company_resolver",
    "financial_data",
}


def test_infer_focus_competition_and_profitability():
    focus = infer_focus_areas("分析宁德时代的动力电池竞争格局和盈利趋势")
    assert "competition" in focus
    assert "profitability" in focus
    assert "valuation" not in focus


def test_infer_focus_business_quality_no_blind_valuation():
    focus = infer_focus_areas("招商银行的经营质量如何")
    assert "business_quality" in focus
    assert "valuation" not in focus


def test_infer_focus_investment_value_includes_valuation():
    focus = infer_focus_areas("分析贵州茅台未来投资价值")
    assert "valuation" in focus


def test_plan_for_competition_query_not_fixed_triple():
    planner = StructuredPlanner(tool_whitelist=_TOOLS)
    plan = planner.build_default_plan(
        query="分析宁德时代的动力电池竞争格局和盈利趋势",
        entity=EntityRef(name="宁德时代", ticker="300750"),
        period=DateRange(start="2021", end="2024", label="2021-2024"),
    )
    ids = [t.id for t in plan.tasks]
    assert "competition_research" in ids
    assert "financial_metrics" in ids
    assert "valuation" not in ids


def test_plan_for_business_quality_query():
    planner = StructuredPlanner(tool_whitelist=_TOOLS)
    plan = planner.build_default_plan(
        query="招商银行的经营质量如何",
        entity=EntityRef(name="招商银行", ticker="600036"),
        period=DateRange(start="2021", end="2024", label="2021-2024"),
    )
    ids = [t.id for t in plan.tasks]
    assert "business_quality_research" in ids
    assert "valuation" not in ids


def test_investment_value_still_has_valuation_triple():
    planner = StructuredPlanner(tool_whitelist=_TOOLS)
    plan = planner.build_default_plan(
        query="分析贵州茅台未来投资价值",
        entity=EntityRef(name="贵州茅台", ticker="600519"),
        period=DateRange(start="2021", end="2024", label="2021-2024"),
    )
    assert [t.id for t in plan.tasks] == [
        "financial_report",
        "financial_metrics",
        "valuation",
    ]


def test_search_query_driven_by_question_not_hardcoded_financials():
    sq = build_search_query(
        entity="宁德时代",
        user_query="分析宁德时代的动力电池竞争格局和盈利趋势",
        task_goal="检索竞争格局",
        focus_areas=["competition"],
    )
    assert "竞争格局" in sq or "竞争" in sq
    assert "EPS" not in sq
    assert "每股净资产" not in sq
    # 任务 topic 隔离：竞争检索不应被盈利焦点词稀释
    assert "净利润" not in sq
    assert "利润上升" not in sq


def test_build_search_query_includes_user_question():
    q = build_search_query(
        entity="宁德时代",
        user_query="动力电池竞争格局和盈利趋势",
        task_goal="检索竞争格局",
        focus_areas=["competition"],
    )
    assert "宁德时代" in q
    assert "竞争" in q


def test_answerability_detects_missing_competition():
    result = assess_answerability(
        query="分析宁德时代竞争格局",
        intent={"focus_areas": ["competition", "profitability"]},
        report={
            "executive_summary": "营收增长良好",
            "sections": [{"title": "财务", "content": "利润上升"}],
        },
        evidence=[{"id": "e1", "content": "净利润同比增长", "document": "年报"}],
        calculations=[{"id": "c1", "metric": "margin", "formula": "x"}],
    )
    assert not result.answered
    assert "competition" in result.unanswered_aspects


def test_quality_gate_replans_on_answerability_gap():
    decision = decide_quality_gate(
        VerificationResult(passed=True, issues=[]),
        retry_count=0,
        answerable=False,
        replan_count=0,
        max_replans=2,
    )
    assert decision.action == "replan"


def test_gap_plan_appends_new_tasks():
    planner = StructuredPlanner(tool_whitelist=_TOOLS)
    base = planner.build_default_plan(
        query="分析宁德时代竞争格局",
        entity=EntityRef(name="宁德时代", ticker="300750"),
        period=DateRange(start="2021", end="2024", label="2021-2024"),
    )
    gap = planner.build_gap_plan(
        query="分析宁德时代竞争格局",
        entity=EntityRef(name="宁德时代", ticker="300750"),
        period=DateRange(start="2021", end="2024", label="2021-2024"),
        unanswered_aspects=["competition"],
        existing=base,
        replan_index=1,
    )
    assert len(gap.tasks) > len(base.tasks)
    assert any("gap_" in t.id or "competition" in t.id for t in gap.tasks)
