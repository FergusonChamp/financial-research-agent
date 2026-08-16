"""FactTable、Grounding 放宽、缺口驱动 gap plan / 早停。"""

from __future__ import annotations

from financial_agent.agent.report_grounding import ground_report_body
from financial_agent.evidence.fact_table import build_fact_table
from financial_agent.evidence.schemas import (
    CalculationResult,
    Claim,
    DateRange,
    EntityRef,
    Evidence,
    ResearchReport,
    ReportSection,
)
from financial_agent.planner.planner import StructuredPlanner
from financial_agent.verification.quality_gate import decide_quality_gate
from financial_agent.evidence.schemas import VerificationResult


def test_fact_table_ingests_evidence_and_keeps_conflict_audit():
    evidence = [
        Evidence(
            id="e1",
            source="akshare://x",
            document="茅台2023",
            period="2023",
            content="营收",
            metadata={
                "ticker": "600519",
                "company": "贵州茅台",
                "provider": "akshare",
                "revenue": 100.0,
            },
        ),
        Evidence(
            id="e2",
            source="other://x",
            document="冲突",
            period="2023",
            content="营收",
            metadata={
                "ticker": "600519",
                "company": "贵州茅台",
                "provider": "other",
                "revenue": 180.0,
            },
        ),
    ]
    table = build_fact_table(evidence=evidence)
    revenues = [f for f in table.list_facts() if f.metric == "revenue"]
    assert revenues
    assert abs(revenues[0].value - 100.0) < 1e-6
    assert table.conflicts()


def test_grounding_allows_evidence_absolute_numbers():
    report = ResearchReport(
        title="t",
        entity="贵州茅台",
        executive_summary="贵州茅台2023年营收120.0亿元，同比增长20%。",
        sections=[ReportSection(title="s", content="净利润60.0亿元。")],
        claims=[],
        status="complete",
    )
    evidence = [
        Evidence(
            id="e1",
            source="akshare://x",
            document="d",
            period="2023",
            content="x",
            metadata={"revenue": 120.0, "net_profit": 60.0, "ticker": "600519"},
        )
    ]
    calcs = [
        CalculationResult(
            id="c1",
            metric="revenue_growth",
            inputs={"current": 120.0, "previous": 100.0},
            formula="x",
            value=0.2,
            unit="ratio",
            period="2022-2023",
            source_evidence_ids=["e1"],
        )
    ]
    grounded, _ = ground_report_body(
        report,
        claims=[],
        calculations=calcs,
        evidence=evidence,
    )
    assert "[未绑定数字已删除]" not in grounded.executive_summary
    assert "[未绑定数字已删除]" not in grounded.sections[0].content


def test_build_gap_plan_uses_missing_fields():
    planner = StructuredPlanner(
        tool_whitelist={
            "financial_retrieval",
            "financial_calculator",
            "company_resolver",
            "financial_data",
        }
    )
    plan = planner.build_gap_plan(
        query="比较贵州茅台和五粮液盈利能力",
        entity=EntityRef(name="贵州茅台", ticker="600519"),
        period=DateRange(start="2022", end="2024", label="2022-2024"),
        unanswered_aspects=["peer_comparison"],
        replan_index=1,
        missing_fields=[
            {
                "code": "missing_metric",
                "entity": "五粮液",
                "ticker": "000858",
                "metric": "gross_margin",
                "period": "2023",
            }
        ],
    )
    ids = [t.id for t in plan.tasks]
    assert any(i.startswith("gap_fields_docs") for i in ids)
    assert any(i.startswith("gap_fields_metrics") for i in ids)
    assert any("000858" in i for i in ids)


def test_quality_gate_stops_when_no_progress():
    decision = decide_quality_gate(
        VerificationResult(passed=True, issues=[]),
        retry_count=0,
        answerable=False,
        replan_count=1,
        max_replans=2,
        no_progress=True,
    )
    assert decision.action == "limited_answer"
    assert decision.reason == "replan_no_progress"
