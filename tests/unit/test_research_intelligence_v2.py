"""Research Intelligence V2：Driver Layer + Thesis Stress Test。"""

from __future__ import annotations

from financial_agent.agent.report import generate_report
from financial_agent.evidence.schemas import (
    CalculationResult,
    Claim,
    Evidence,
    ResearchPlan,
)
from financial_agent.signals import build_analysis_signals, build_research_drivers, build_scenarios
from financial_agent.thesis import compose_research_thesis


def _calc(metric: str, value: float, period: str) -> CalculationResult:
    return CalculationResult(
        id=f"calc_{metric}_{period}",
        metric=metric,
        inputs={},
        formula=metric,
        value=value,
        unit="ratio",
        period=period,
        source_evidence_ids=["ev1"],
    )


def test_margin_deteriorating_yields_mechanism_impact():
    signals, _ = build_analysis_signals(
        facts=[],
        calculations=[
            _calc("cagr", 0.16, "2021-2024"),
            _calc("gross_margin", 0.45, "2021"),
            _calc("gross_margin", 0.38, "2024"),
            _calc("earnings_growth", 0.05, "2024"),
        ],
        evidence=[],
        focus_areas=["growth", "profitability"],
    )
    drivers = build_research_drivers(signals=signals, annotations=[])
    assert drivers
    by_name = {d.driver: d for d in drivers}
    assert "cost_increase" in by_name or "pricing_pressure" in by_name or "volume_over_profit" in by_name
    for d in drivers:
        assert d.mechanism
        assert d.impact
        for banned in ("买入", "卖出", "目标价"):
            assert banned not in d.mechanism
            assert banned not in d.impact


def test_thesis_stress_test_fields():
    signals, lims = build_analysis_signals(
        facts=[],
        calculations=[
            _calc("cagr", 0.16, "2021-2024"),
            _calc("gross_margin", 0.45, "2021"),
            _calc("gross_margin", 0.38, "2024"),
            _calc("roe", 0.18, "2024"),
        ],
        evidence=[],
        focus_areas=["growth", "profitability", "risk"],
    )
    drivers = build_research_drivers(
        signals=signals,
        annotations=[
            {
                "evidence_id": "ev_r",
                "research_topic": "risk",
                "relevance": "high",
                "supports": ["risk_disclosure"],
                "stance": "contradicts",
            }
        ],
        signal_limitations=lims,
    )
    thesis, counter = compose_research_thesis(
        signals=signals,
        annotations=[
            {
                "evidence_id": "ev_r",
                "research_topic": "risk",
                "relevance": "high",
                "supports": ["risk_disclosure"],
                "stance": "contradicts",
            }
        ],
        research_drivers=drivers,
        signal_limitations=lims,
        focus_areas=["growth", "profitability", "risk"],
    )
    assert thesis is not None
    assert thesis.supporting_points
    assert thesis.key_unknowns
    assert thesis.validation_questions
    assert thesis.counter_arguments
    text = thesis.statement + "".join(thesis.validation_questions)
    for banned in ("买入", "卖出", "看多", "目标价"):
        assert banned not in text
    assert counter.suggested_retrieval_goals


def test_scenarios_absorb_research_drivers():
    signals, _ = build_analysis_signals(
        facts=[],
        calculations=[
            _calc("cagr", 0.16, "2021-2024"),
            _calc("gross_margin", 0.4, "2021"),
            _calc("gross_margin", 0.42, "2024"),
        ],
        evidence=[],
        focus_areas=["growth", "profitability"],
    )
    drivers = build_research_drivers(signals=signals)
    scns = build_scenarios(
        signals,
        focus_areas=["growth", "profitability"],
        research_drivers=[d.model_dump() for d in drivers],
    )
    assert len(scns) == 3
    all_drv = {x for s in scns for x in s.drivers}
    # 至少吸收了部分 research driver 名称或保留规则驱动
    assert all_drv


def test_report_includes_drivers_and_stress_test():
    plan = ResearchPlan(entity="600519", tasks=[])
    signals, _ = build_analysis_signals(
        facts=[],
        calculations=[
            _calc("cagr", 0.12, "2021-2024"),
            _calc("gross_margin", 0.40, "2021"),
            _calc("gross_margin", 0.35, "2024"),
        ],
        evidence=[],
        focus_areas=["growth", "profitability"],
    )
    drivers = build_research_drivers(signals=signals)
    thesis, counter = compose_research_thesis(
        signals=signals,
        research_drivers=drivers,
        focus_areas=["growth", "profitability"],
    )
    report = generate_report(
        plan=plan,
        claims=[
            Claim(
                id="c1",
                text="收入保持增长但利润率承压",
                claim_type="analytical",
            )
        ],
        evidence=[
            Evidence(
                id="e1",
                source="disclosure",
                document="annual",
                content="业务扩张与利润率变化相关论述。" * 5,
            )
        ],
        calculations=[_calc("cagr", 0.12, "2021-2024")],
        intent={"focus_areas": ["growth", "profitability"]},
        analysis_signals=[s.model_dump() for s in signals],
        research_drivers=[d.model_dump() for d in drivers],
        scenarios=[
            s.model_dump()
            for s in build_scenarios(
                signals,
                focus_areas=["growth"],
                research_drivers=[d.model_dump() for d in drivers],
            )
        ],
        research_thesis=thesis.model_dump() if thesis else None,
        counter_check=counter.model_dump(),
    )
    ids = {s.id for s in report.sections}
    assert "research_drivers" in ids
    assert "research_thesis" in ids
    thesis_sec = next(s for s in report.sections if s.id == "research_thesis")
    assert "验证问题" in thesis_sec.content or "关键未知" in thesis_sec.content
    drv_sec = next(s for s in report.sections if s.id == "research_drivers")
    assert "机制" in drv_sec.content

