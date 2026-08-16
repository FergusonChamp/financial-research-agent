"""报告 Grounding 与动态 DAG 投影测试。"""

from __future__ import annotations

from financial_agent.agent.report_grounding import ground_report_body
from financial_agent.evidence.schemas import (
    CalculationResult,
    Claim,
    ReportSection,
    ResearchReport,
)
from research_api.services.state_projector import project_snapshot


def test_grounding_scrubs_ungrounded_numbers():
    calc = CalculationResult(
        id="c1",
        metric="revenue_growth",
        inputs={"current": 120, "previous": 100},
        formula="x",
        value=0.2,
        unit="ratio",
        source_evidence_ids=["e1"],
    )
    report = ResearchReport(
        title="t",
        entity="宁德时代",
        executive_summary="增长 20%，同时编造市占率 88.8%",
        sections=[
            ReportSection(
                title="问题回答",
                content="收入增长 20%，市占率 88.8%",
                claims=[],
            )
        ],
        claims=[],
        confidence=0.8,
    )
    grounded, _ = ground_report_body(report, claims=[], calculations=[calc])
    assert "88.8" not in grounded.executive_summary
    assert "未绑定数字已删除" in grounded.executive_summary
    assert grounded.status == "degraded"


def test_dynamic_sections_preserved_in_projector():
    state = {
        "entity": {"name": "宁德时代", "ticker": "300750"},
        "plan": {
            "entity": "宁德时代",
            "tasks": [
                {
                    "id": "competition_research",
                    "type": "research",
                    "goal": "竞争格局",
                    "depends": [],
                },
                {
                    "id": "financial_metrics",
                    "type": "financial_analysis",
                    "goal": "盈利趋势",
                    "depends": ["competition_research"],
                    "metrics": ["revenue_growth", "cagr", "net_margin"],
                },
            ],
            "execution_order": ["competition_research", "financial_metrics"],
        },
        "task_status": {
            "competition_research": "succeeded",
            "financial_metrics": "succeeded",
        },
        "evidence_ledger": [
            {
                "id": "e1",
                "source": "ashare://peer_universe",
                "document": "竞争对照",
                "content": "同行对照",
                "page": 3,
                "metadata": {"topic": "competition", "page": 3},
            }
        ],
        "calculations": [
            {
                "id": "c1",
                "metric": "revenue_growth",
                "inputs": {"current": 1, "previous": 1},
                "formula": "x",
                "value": 0.1,
                "unit": "ratio",
                "source_evidence_ids": ["e1"],
            }
        ],
        "claims": [
            {
                "id": "cl1",
                "text": "增长 10%",
                "evidence_ids": ["e1"],
                "calculation_ids": ["c1"],
                "claim_type": "numeric",
                "confidence": 0.8,
            }
        ],
        "report": {
            "title": "研究",
            "entity": "宁德时代",
            "executive_summary": "摘要",
            "sections": [
                {
                    "id": "answer",
                    "title": "问题回答",
                    "content": "竞争与盈利",
                    "claims": ["cl1"],
                    "kind": "answer",
                },
                {
                    "id": "competition",
                    "title": "竞争格局深度",
                    "content": "同行对照证据",
                    "claims": ["cl1"],
                    "kind": "competition",
                },
            ],
            "status": "complete",
            "confidence": 0.7,
        },
        "verification": {"passed": True, "issues": []},
        "node_domain_status": {
            "resolve_entity": "done",
            "planning": "done",
            "report": "done",
        },
        "run_status": "completed",
    }
    snap = project_snapshot(
        research_id="r1",
        query="竞争格局和盈利趋势",
        status="completed",
        state=state,
    )
    titles = [s["title"] for s in snap["report"]["sections"]]
    assert "竞争格局深度" in titles
    assert "问题回答" in titles
    # DAG 含真实任务节点，且无孤立 Valuation skipped stage（无估值任务）
    node_ids = {n["id"] for n in snap["graph"]["nodes"]}
    assert "competition_research" in node_ids
    assert "financial_metrics" in node_ids
    assert "valuation" not in node_ids
    # Evidence 保留页码
    assert snap["evidence"][0].get("page") == 3


def test_formula_recompute_catches_bad_calc():
    from financial_agent.evidence.schemas import Evidence
    from financial_agent.verification.citation import verify_claims

    evidence = [
        Evidence(
            id="e1", source="s", document="d", content="营收数据 增长", period="2024"
        )
    ]
    calc = CalculationResult(
        id="c1",
        metric="revenue_growth",
        inputs={"current": 120, "previous": 100},
        formula="x",
        value=0.99,  # 错误值
        unit="ratio",
        source_evidence_ids=["e1"],
    )
    claims = [
        Claim(
            id="cl1",
            text="增长 99%",
            evidence_ids=["e1"],
            calculation_ids=["c1"],
            claim_type="numeric",
            confidence=0.5,
        )
    ]
    result = verify_claims(claims, evidence, [calc], period="2021-2024")
    assert not result.passed
    assert any(i.code == "formula_recompute_mismatch" for i in result.issues)
