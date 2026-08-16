"""Research Procedure Orchestration 单测。"""

from __future__ import annotations

from financial_agent.evidence.schemas import (
    DateRange,
    EntityRef,
    TaskStatus,
)
from financial_agent.planner.planner import StructuredPlanner
from financial_agent.research.capabilities import resolve_capability_plan
from financial_agent.research.framework import build_research_framework
from financial_agent.research.procedure import (
    build_research_procedure,
    propagate_blocked,
    step_task_id,
    task_ids_for_step,
    tasks_from_procedure,
)
from financial_agent.research.requirements import framework_to_requirements


def _investment_bundle():
    fw = build_research_framework(
        query="分析贵州茅台未来投资价值",
        entities=[EntityRef(name="贵州茅台", ticker="600519")],
        period=DateRange(start="2022", end="2024", label="2022-2024"),
        focus_areas=["valuation", "growth", "profitability", "risk"],
    )
    schema = framework_to_requirements(fw)
    cap, schema = resolve_capability_plan(schema)
    proc = build_research_procedure(fw, schema, cap)
    return fw, schema, cap, proc


def test_investment_procedure_has_growth_profitability_valuation_risk():
    _, _, _, proc = _investment_bundle()
    ids = {s.id for s in proc.steps}
    assert "historical_growth" in ids
    assert "profitability" in ids
    assert "valuation" in ids
    assert "risk_analysis" in ids
    assert proc.question_type == "company_investment_analysis"


def test_peer_procedure_same_metrics_for_both_entities():
    fw = build_research_framework(
        query="比较贵州茅台和五粮液盈利能力",
        entities=[
            EntityRef(name="贵州茅台", ticker="600519"),
            EntityRef(name="五粮液", ticker="000858"),
        ],
        compare_entities=[EntityRef(name="五粮液", ticker="000858")],
        period=DateRange(start="2022", end="2024", label="2022-2024"),
        focus_areas=["peer_comparison", "profitability"],
    )
    schema = framework_to_requirements(fw)
    cap, schema = resolve_capability_plan(schema)
    proc = build_research_procedure(fw, schema, cap)
    assert proc.question_type == "peer_comparison"
    matrix = next(s for s in proc.steps if s.id == "financial_metrics_matrix")
    # 同口径：每个 metric 两侧实体都应出现（若 schema 有）
    metrics_by_entity: dict[str, set[str]] = {}
    for rid in matrix.requirement_ids:
        parts = rid.split(".")
        if len(parts) >= 2:
            metrics_by_entity.setdefault(parts[0], set()).add(parts[1])
    if len(metrics_by_entity) >= 2:
        sets = list(metrics_by_entity.values())
        assert sets[0] == sets[1]


def test_profitability_depends_on_historical_growth():
    _, _, _, proc = _investment_bundle()
    profit = next(s for s in proc.steps if s.id == "profitability")
    assert "historical_growth" in profit.depends_on


def test_failure_propagation_blocks_dependents_not_risk():
    _, _, _, proc = _investment_bundle()
    by_id = {s.id: s for s in proc.steps}
    growth_tids = task_ids_for_step(by_id["historical_growth"])
    profit_tids = task_ids_for_step(by_id["profitability"])
    risk_tids = task_ids_for_step(by_id["risk_analysis"])
    status = {
        growth_tids[0]: TaskStatus.FAILED.value,
        **{tid: TaskStatus.PENDING.value for tid in profit_tids},
        **{tid: TaskStatus.PENDING.value for tid in risk_tids},
        **{
            tid: TaskStatus.PENDING.value
            for tid in task_ids_for_step(by_id["financial_quality"])
        },
        **{
            tid: TaskStatus.PENDING.value
            for tid in task_ids_for_step(by_id["valuation"])
        },
        step_task_id("business_overview"): TaskStatus.SUCCEEDED.value,
    }
    updated = propagate_blocked(proc, status)
    for tid in profit_tids:
        assert updated[tid] == TaskStatus.BLOCKED.value
    # should 步骤不参与阻塞传播（financial_quality / risk_analysis）
    for tid in task_ids_for_step(by_id["financial_quality"]):
        assert updated[tid] == TaskStatus.PENDING.value
    for tid in task_ids_for_step(by_id["valuation"]):
        assert updated[tid] == TaskStatus.BLOCKED.value
    # risk 不依赖 growth，应保持可执行
    for tid in risk_tids:
        assert updated[tid] == TaskStatus.PENDING.value


def test_gap_replan_only_appends_profitability_step():
    planner = StructuredPlanner(
        tool_whitelist={
            "financial_retrieval",
            "financial_calculator",
            "company_resolver",
            "financial_data",
        }
    )
    entity = EntityRef(name="贵州茅台", ticker="600519")
    period = DateRange(start="2022", end="2024", label="2022-2024")
    _, _, _, proc = _investment_bundle()
    base = planner.build_capability_driven_plan(
        query="分析贵州茅台盈利能力",
        entity=entity,
        period=period,
        research_procedure=proc.model_dump(),
        focus_areas=["profitability"],
    )
    before_ids = {t.id for t in base.tasks}
    gap = planner.build_gap_plan(
        query="分析贵州茅台盈利能力",
        entity=entity,
        period=period,
        unanswered_aspects=["profitability"],
        existing=base,
        replan_index=1,
        missing_fields=[
            {
                "code": "missing_metric",
                "ticker": "600519",
                "metric": "roe",
                "period": "2024",
            }
        ],
        research_procedure=proc.model_dump(),
    )
    added = [t for t in gap.tasks if t.id not in before_ids]
    assert added
    assert all(t.procedure_step_id == "profitability" for t in added)
    assert not any(t.procedure_step_id == "valuation" for t in added)


def test_tasks_from_procedure_bind_step_ids():
    _, _, _, proc = _investment_bundle()
    tasks = tasks_from_procedure(
        proc,
        entity=EntityRef(name="贵州茅台", ticker="600519"),
        period=DateRange(start="2022", end="2024", label="2022-2024"),
    )
    assert tasks
    assert all(t.procedure_step_id for t in tasks if t.method != "blocked_no_capability")
    profit = next(t for t in tasks if t.procedure_step_id == "profitability")
    assert step_task_id("historical_growth") in profit.depends
