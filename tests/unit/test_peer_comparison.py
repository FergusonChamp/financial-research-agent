"""双公司对比：实体解析、计划任务、检索焦点。"""

from __future__ import annotations

from financial_agent.evidence.schemas import DateRange, EntityRef
from financial_agent.planner.intent import (
    build_search_query,
    infer_focus_areas,
    is_comparison_query,
)
from financial_agent.planner.planner import StructuredPlanner
from financial_agent.providers.ashare.entity_provider import AshareEntityProvider
from financial_agent.verification.answerability import assess_answerability


_TOOLS = {
    "financial_retrieval",
    "financial_calculator",
    "company_resolver",
    "financial_data",
}


def test_is_comparison_query():
    assert is_comparison_query(
        "比较贵州茅台（600519）和五粮液（000858）近三年的盈利能力"
    )
    assert not is_comparison_query("分析贵州茅台未来投资价值")


def test_infer_focus_includes_peer_comparison():
    focus = infer_focus_areas(
        "比较贵州茅台和五粮液近三年的盈利能力，重点分析毛利率、净利率和ROE差异"
    )
    assert "peer_comparison" in focus
    assert "profitability" in focus


def test_resolve_all_two_tickers(monkeypatch):
    provider = AshareEntityProvider()
    provider._loaded = True
    provider._by_code = {
        "600519": "贵州茅台",
        "000858": "五粮液",
    }
    provider._by_name = {
        "贵州茅台": "600519",
        "五粮液": "000858",
    }
    monkeypatch.setattr(provider, "_lookup_industry", lambda _c: None)
    ents = provider.resolve_all(
        "比较贵州茅台（600519）和五粮液（000858）近三年的盈利能力"
    )
    tickers = [e.ticker for e in ents]
    assert tickers == ["600519", "000858"]


def test_plan_creates_peer_retrieval_tasks():
    planner = StructuredPlanner(tool_whitelist=_TOOLS)
    plan = planner.build_default_plan(
        query="比较贵州茅台和五粮液近三年的盈利能力，重点分析毛利率、净利率和ROE差异",
        entity=EntityRef(name="贵州茅台", ticker="600519"),
        period=DateRange(start="2022", end="2024", label="2022-2024"),
        compare_entities=[EntityRef(name="五粮液", ticker="000858")],
    )
    ids = [t.id for t in plan.tasks]
    assert "financial_report" in ids
    assert "financial_report_000858" in ids
    assert "financial_metrics" in ids
    assert "valuation" not in ids
    peer_task = next(t for t in plan.tasks if t.id == "financial_report_000858")
    assert peer_task.retrieval_filters.get("ticker") == "000858"
    assert peer_task.retrieval_filters.get("company") == "五粮液"
    calc = next(t for t in plan.tasks if t.id == "financial_metrics")
    assert "financial_report_000858" in calc.depends


def test_ensure_focus_coverage_adds_peer_after_llm_plan():
    planner = StructuredPlanner(tool_whitelist=_TOOLS)
    thin = planner.build_default_plan(
        query="分析贵州茅台盈利能力",
        entity=EntityRef(name="贵州茅台", ticker="600519"),
        period=DateRange(start="2022", end="2024", label="2022-2024"),
    )
    # 模拟 LLM 只规划了主公司
    covered = planner.ensure_focus_coverage(
        thin,
        query="比较贵州茅台和五粮液近三年盈利能力差异",
        entity=EntityRef(name="贵州茅台", ticker="600519"),
        period=DateRange(start="2022", end="2024", label="2022-2024"),
        focus_areas=["profitability", "peer_comparison"],
        compare_entities=[EntityRef(name="五粮液", ticker="000858")],
    )
    assert any(t.id == "financial_report_000858" for t in covered.tasks)


def test_retrieval_query_uses_peer_company_filter():
    sq = build_search_query(
        entity="五粮液",
        user_query="比较贵州茅台和五粮液近三年盈利能力差异",
        task_goal="获取对比公司五粮液财务摘要",
        focus_areas=["peer_compare"],
        peer_names=["五粮液"],
    )
    assert "五粮液" in sq
    assert "EPS" not in sq


def test_answerability_requires_peer_evidence():
    result = assess_answerability(
        query="比较贵州茅台和五粮液盈利能力",
        intent={
            "kind": "peer_comparison",
            "focus_areas": ["profitability", "peer_comparison"],
            "compare_entities": [{"name": "五粮液", "ticker": "000858"}],
        },
        report={
            "executive_summary": "茅台毛利率很高，盈利能力强",
            "sections": [{"title": "财务", "content": "贵州茅台利润率领先"}],
        },
        evidence=[
            {
                "id": "e1",
                "content": "贵州茅台净利润增长",
                "document": "年报",
                "metadata": {"ticker": "600519", "company": "贵州茅台"},
            }
        ],
        calculations=[{"id": "c1", "metric": "margin", "formula": "x"}],
    )
    assert not result.answered
    assert "peer_comparison" in result.unanswered_aspects
