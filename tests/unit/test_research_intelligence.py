"""Research Intelligence：procedure / annotate 专属用例（thesis/scenario/report 见 v2）。"""

from __future__ import annotations

from financial_agent.evidence.annotate import annotate_evidence_rules
from financial_agent.evidence.schemas import EntityRef
from financial_agent.research.procedure.compose import compose_steps_from_focus
from financial_agent.research.procedure.gaps import resolve_procedure_gaps
from financial_agent.research.procedure.schema import ResearchProcedure, ResearchStep
from financial_agent.research.procedure.tasks import tasks_from_procedure


def test_investment_compose_forces_qual_must():
    steps = compose_steps_from_focus(
        focus_areas=["valuation", "growth"],
        question_type="company_investment_analysis",
    )
    by_id = {s.id: s for s in steps}
    for sid in ("business_overview", "competition_landscape", "risk_analysis"):
        assert sid in by_id
        assert by_id[sid].priority == "must"


def test_qualitative_step_one_task_per_topic():
    step = ResearchStep(
        id="risk_analysis",
        name="风险分析",
        objective="覆盖风险主题",
        capability_id="qualitative_topic_research",
        research_methods=["disclosure_search"],
        required_capabilities=["qualitative_topic_research"],
        priority="must",
        input_requirements=["risk", "policy"],
        output_types=["risk_notes"],
        completion_criteria=["risk_covered"],
    )
    proc = ResearchProcedure(
        question_type="risk_analysis",
        research_question="risk",
        steps=[step],
        execution_order=["risk_analysis"],
    )
    tasks = tasks_from_procedure(
        proc, entity=EntityRef(name="贵州茅台", ticker="600519")
    )
    ids = {t.id for t in tasks}
    assert "proc_risk_analysis__risk" in ids
    assert "proc_risk_analysis__policy" in ids
    assert len(tasks) >= 2


def test_failed_qual_task_emits_uncovered_gap():
    proc = ResearchProcedure(
        question_type="risk_analysis",
        research_question="risk",
        steps=[
            ResearchStep(
                id="risk_analysis",
                name="风险",
                objective="风险",
                capability_id="qualitative_topic_research",
                research_methods=["disclosure_search"],
                required_capabilities=["qualitative_topic_research"],
                priority="must",
                input_requirements=["risk", "policy"],
            )
        ],
        execution_order=["risk_analysis"],
    )
    gaps = resolve_procedure_gaps(
        procedure=proc,
        task_status={
            "proc_risk_analysis__risk": "failed",
            "proc_risk_analysis__policy": "succeeded",
        },
    )
    assert any(g.reason == "qualitative_topic_uncovered" for g in gaps)
    assert any(g.metric == "risk" for g in gaps)


def test_annotate_evidence_rules_tags_risk():
    body = (
        "公司面临的主要风险包括渠道库存与监管合规风险，"
        "以及行业政策变化带来的不确定性，存在处罚与诉讼可能。"
    ) * 2
    updated, anns = annotate_evidence_rules(
        [
            {
                "id": "ev1",
                "content": body,
                "metadata": {"provider": "tavily", "topic": "risk"},
            }
        ]
    )
    assert anns
    assert anns[0]["research_topic"] == "risk"
    assert updated[0]["metadata"]["relevance"] in {"high", "medium"}
    assert "risk_disclosure" in (anns[0].get("supports") or [])
