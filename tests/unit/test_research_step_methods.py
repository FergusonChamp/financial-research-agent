"""ResearchStep 方法语义与 method-aware task 展开单测。"""

from __future__ import annotations

from financial_agent.evidence.schemas import (
    DateRange,
    EntityRef,
    TaskStatus,
)
from financial_agent.planner.planner import StructuredPlanner
from financial_agent.research.capabilities import (
    get_default_registry,
    resolve_capability_plan,
)
from financial_agent.research.capabilities.schema import (
    CapabilityAssignment,
    CapabilityPlan,
)
from financial_agent.research.framework import build_research_framework
from financial_agent.research.procedure import (
    ResearchStep,
    build_research_procedure,
    resolve_procedure_gaps,
    step_method_task_id,
    tasks_from_procedure,
)
from financial_agent.research.procedure.execution_graph import task_ids_for_step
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


def test_investment_template_profitability_methods_nonempty():
    _, _, _, proc = _investment_bundle()
    ids = {s.id for s in proc.steps}
    assert "historical_growth" in ids
    assert "profitability" in ids
    assert "valuation" in ids
    assert "risk_analysis" in ids
    profit = next(s for s in proc.steps if s.id == "profitability")
    assert profit.research_methods
    assert "metric_collection" in profit.research_methods
    assert "margin_analysis" in profit.research_methods
    assert len(profit.required_capabilities) >= 2


def test_profitability_expands_to_retrieval_and_calculation_tasks():
    _, _, _, proc = _investment_bundle()
    tasks = tasks_from_procedure(
        proc,
        entity=EntityRef(name="贵州茅台", ticker="600519"),
        period=DateRange(start="2022", end="2024", label="2022-2024"),
    )
    profit_tasks = [t for t in tasks if t.procedure_step_id == "profitability"]
    assert len(profit_tasks) >= 2
    caps = {t.capability_id for t in profit_tasks}
    assert "financial_metric_retrieval" in caps
    assert "financial_metric_calculation" in caps
    methods = {t.method for t in profit_tasks}
    assert "metric_collection" in methods
    assert "margin_analysis" in methods
    # 同 step 内 calc 依赖 retrieval
    retrieval = next(t for t in profit_tasks if t.method == "metric_collection")
    calc = next(t for t in profit_tasks if t.method == "margin_analysis")
    assert retrieval.id in calc.depends


def test_method_gap_only_appends_missing_method_task():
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
    collection_tid = step_method_task_id("profitability", "metric_collection")
    analysis_tid = step_method_task_id("profitability", "margin_analysis")
    task_status = {
        collection_tid: TaskStatus.SUCCEEDED.value,
        analysis_tid: TaskStatus.PENDING.value,
    }
    # 显式 method gap + task_status 双重信号
    gap = planner.build_gap_plan(
        query="分析贵州茅台盈利能力",
        entity=entity,
        period=period,
        unanswered_aspects=["profitability"],
        existing=base,
        replan_index=1,
        missing_fields=[
            {
                "gap_type": "method",
                "method": "margin_analysis",
                "metric": "roe",
                "ticker": "600519",
                "reason": "method_incomplete",
            }
        ],
        research_procedure=proc.model_dump(),
        task_status=task_status,
    )
    added = [t for t in gap.tasks if t.id not in before_ids]
    assert added
    assert all(t.method == "margin_analysis" for t in added)
    assert all(t.procedure_step_id == "profitability" for t in added)
    assert all(t.capability_id == "financial_metric_calculation" for t in added)
    assert not any(t.method == "metric_collection" for t in added)


def test_capability_unsupported_blocks_not_succeeded():
    fw = build_research_framework(
        query="分析贵州茅台市场份额",
        entities=[EntityRef(name="贵州茅台", ticker="600519")],
        period=DateRange(start="2022", end="2024", label="2022-2024"),
        focus_areas=["competition"],
    )
    schema = framework_to_requirements(fw)
    # 注入无能力 requirement
    from financial_agent.research.requirements import RequirementItem

    schema.requirements.append(
        RequirementItem(
            id="600519.market_share",
            entity="600519",
            metric="market_share",
            period="2024",
            required=True,
            status="pending",
        )
    )
    # 空 registry：任何 capability 均 unsupported
    empty_reg = get_default_registry().__class__()
    # 使用无 market_share 支持的默认 registry + 强制 assignment unmatched
    cap_plan = CapabilityPlan(
        question_type=schema.question_type,
        research_question=schema.research_question,
        assignments=[
            CapabilityAssignment(
                requirement_id="600519.market_share",
                capability_id=None,
                matched=False,
                status="unsupported",
                reason="no_capability_available",
            )
        ],
        blocked_requirements=["600519.market_share"],
        coverage_score=0.0,
    )
    # 构造仅含 unsupported 步的迷你 procedure
    from financial_agent.research.procedure.schema import ResearchProcedure

    step = ResearchStep(
        id="market_share_step",
        name="Market Share",
        objective="获取市场份额",
        capability_id=None,
        research_methods=["metric_collection"],
        required_capabilities=["nonexistent_capability"],
        requirement_ids=["600519.market_share"],
        input_requirements=["market_share"],
        status="unsupported",
    )
    proc = ResearchProcedure(
        question_type="competition_analysis",
        research_question=schema.research_question,
        steps=[step],
        execution_order=["market_share_step"],
        coverage_requirements=["600519.market_share"],
    )
    tasks = tasks_from_procedure(
        proc,
        entity=EntityRef(name="贵州茅台", ticker="600519"),
        period=DateRange(start="2022", end="2024", label="2022-2024"),
        registry=empty_reg,
    )
    assert tasks
    assert all(t.method == "blocked_no_capability" for t in tasks)
    assert all(t.capability_id is None for t in tasks)

    gaps = resolve_procedure_gaps(
        proc,
        missing_fields=[
            {"metric": "market_share", "ticker": "600519", "code": "missing_metric"}
        ],
    )
    assert gaps
    assert all(g.gap_type == "capability" for g in gaps)

    planner = StructuredPlanner(
        tool_whitelist={
            "financial_retrieval",
            "financial_calculator",
            "company_resolver",
            "financial_data",
        }
    )
    base = planner.build_capability_driven_plan(
        query="分析贵州茅台市场份额",
        entity=EntityRef(name="贵州茅台", ticker="600519"),
        period=DateRange(start="2022", end="2024", label="2022-2024"),
        research_procedure=proc.model_dump(),
        capability_plan=cap_plan.model_dump(),
    )
    before = {t.id for t in base.tasks}
    gap_plan = planner.build_gap_plan(
        query="分析贵州茅台市场份额",
        entity=EntityRef(name="贵州茅台", ticker="600519"),
        period=DateRange(start="2022", end="2024", label="2022-2024"),
        unanswered_aspects=["competition"],
        existing=base,
        replan_index=1,
        missing_fields=[
            {"metric": "market_share", "ticker": "600519", "code": "missing_metric"}
        ],
        research_procedure=proc.model_dump(),
    )
    added = [t for t in gap_plan.tasks if t.id not in before]
    # capability gap：禁止生成假成功 retrieval
    assert not any(
        t.capability_id and t.method != "blocked_no_capability" for t in added
    )


def test_task_ids_for_multi_method_step():
    step = ResearchStep(
        id="profitability",
        name="P",
        objective="o",
        capability_id="financial_metric_retrieval",
        research_methods=["metric_collection", "margin_analysis"],
        required_capabilities=[
            "financial_metric_retrieval",
            "financial_metric_calculation",
        ],
    )
    ids = task_ids_for_step(step)
    assert len(ids) == 2
    assert step_method_task_id("profitability", "metric_collection") in ids
    assert step_method_task_id("profitability", "margin_analysis") in ids
