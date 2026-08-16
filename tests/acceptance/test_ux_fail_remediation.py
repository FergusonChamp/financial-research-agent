"""用户测试问题验收：代词、验证、竞争计划、银行缺口、UI 投影。"""

from __future__ import annotations

from financial_agent.evidence.schemas import (
    CalculationResult,
    Claim,
    Evidence,
    EntityRef,
    DateRange,
)
from financial_agent.planner.intent import infer_focus_areas
from financial_agent.planner.planner import StructuredPlanner
from financial_agent.verification.citation import verify_claims
from research_api.services.state_projector import project_snapshot
from research_api.store.session_store import SessionStore


def test_maotai_pe_period_2026_does_not_hard_fail():
    evidence = [
        Evidence(
            id="e1",
            source="s",
            document="市场快照",
            content="贵州茅台 PE 约 32x",
            period="2026",
        )
    ]
    calc = CalculationResult(
        id="c1",
        metric="pe",
        inputs={"price": 1600, "eps": 50},
        formula="price/eps",
        value=32.0,
        unit="x",
        period="2026",
        source_evidence_ids=["e1"],
    )
    claims = [
        Claim(
            id="cl1",
            text="贵州茅台 当前 PE 为 32.00x，同业比较不可用",
            evidence_ids=["e1"],
            calculation_ids=["c1"],
            claim_type="numeric",
        )
    ]
    result = verify_claims(
        claims, evidence, [calc], period="2021-2024", require_calculations=True
    )
    assert result.passed
    assert not any(
        i.code == "period_mismatch" and i.severity == "error" for i in result.issues
    )


def test_single_year_in_analysis_range_ok():
    calc = CalculationResult(
        id="c1",
        metric="revenue_growth",
        inputs={"current": 120, "previous": 100},
        formula="x",
        value=0.2,
        unit="ratio",
        period="2023",
        source_evidence_ids=["e1"],
    )
    claims = [
        Claim(
            id="cl1",
            text="增长 20.00%",
            evidence_ids=["e1"],
            calculation_ids=["c1"],
            claim_type="numeric",
        )
    ]
    evidence = [Evidence(id="e1", source="s", document="d", content="营收", period="2023")]
    result = verify_claims(claims, evidence, [calc], period="2021-2024")
    assert result.passed


def test_competition_focus_ensures_competition_task():
    planner = StructuredPlanner(model_router=None)
    plan = planner.build_default_plan(
        query="分析宁德时代竞争格局和盈利趋势",
        entity=EntityRef(name="宁德时代", ticker="300750"),
        period=DateRange(start="2021", end="2024", label="2021-2024"),
        focus_areas=infer_focus_areas("分析宁德时代竞争格局和盈利趋势"),
    )
    topics = [
        (t.retrieval_filters or {}).get("topic")
        for t in plan.tasks
    ]
    assert "competition" in topics
    assert any(
        t.type.value in {"calculation", "financial_analysis"} for t in plan.tasks
    )


def test_bank_focus_declares_gap_metrics():
    focus = infer_focus_areas("分析平安银行资产质量和资本充足率")
    assert "bank_metrics" in focus or "business_quality" in focus
    planner = StructuredPlanner(model_router=None)
    plan = planner.build_default_plan(
        query="分析平安银行资产质量和资本充足率",
        entity=EntityRef(name="平安银行", ticker="000001"),
        period=DateRange(start="2021", end="2024", label="2021-2024"),
        focus_areas=focus,
    )
    plan = planner.ensure_focus_coverage(
        plan,
        query="分析平安银行资产质量和资本充足率",
        entity=EntityRef(name="平安银行", ticker="000001"),
        period=DateRange(start="2021", end="2024", label="2021-2024"),
        focus_areas=focus,
    )
    assert any(t.id == "bank_metrics_gap" for t in plan.tasks)


def test_degraded_run_quality_gate_not_failed_in_projector():
    state = {
        "run_status": "degraded",
        "entity": {"name": "贵州茅台", "ticker": "600519"},
        "plan": {
            "entity": "贵州茅台",
            "tasks": [
                {
                    "id": "financial_report",
                    "type": "retrieval",
                    "goal": "r",
                    "depends": [],
                }
            ],
        },
        "task_status": {"financial_report": "succeeded"},
        "node_domain_status": {
            "resolve_entity": "done",
            "planning": "done",
            "retrieval": "done",
            "report": "degraded",
            "verification": "done",
            "quality_gate": "degraded",
        },
        "evidence_ledger": [{"id": "e1", "source": "s", "document": "d", "content": "x"}],
        "calculations": [],
        "claims": [],
        "report": {
            "title": "t",
            "entity": "贵州茅台",
            "executive_summary": "partial",
            "sections": [{"title": "问题回答", "content": "部分答案", "claims": []}],
            "status": "degraded",
            "confidence": 0.3,
        },
        "verification": {
            "passed": True,
            "issues": [],
            "warning_codes": ["semantic_citation_weak"],
        },
        "gate_action": "pass",
    }
    snap = project_snapshot(
        research_id="r",
        query="分析贵州茅台",
        status="degraded",
        state=state,
    )
    by_id = {n["id"]: n["status"] for n in snap["graph"]["nodes"]}
    assert by_id.get("quality_gate") == "degraded"
    assert by_id.get("quality_gate") != "failed"


def test_entity_error_skips_verification_quality_gate():
    state = {
        "run_status": "failed",
        "entity_error": "entity_not_found",
        "entity": {"name": None, "ticker": None},
        "plan": {"tasks": []},
        "task_status": {},
        "node_domain_status": {"resolve_entity": "failed", "planning": "skipped"},
        "evidence_ledger": [],
        "calculations": [],
        "claims": [],
        "report": {
            "title": "d",
            "entity": "",
            "executive_summary": "fail",
            "sections": [],
            "status": "degraded",
            "confidence": 0.0,
        },
        "verification": {"passed": False, "issues": [{"code": "no_evidence"}]},
        "gate_action": "failed",
    }
    snap = project_snapshot(
        research_id="r",
        query="它的毛利率",
        status="failed",
        state=state,
    )
    by_id = {n["id"]: n["status"] for n in snap["graph"]["nodes"]}
    assert by_id["resolve_entity"] == "failed"
    assert by_id.get("verification") == "skipped"
    assert by_id.get("quality_gate") == "skipped"


def test_session_store_keeps_entity_on_failed_update(tmp_path):
    store = SessionStore(root=tmp_path / "sessions")
    store.get_or_create(session_id="s1")
    store.update("s1", last_entity={"name": "贵州茅台", "ticker": "600519"})
    loaded = store.get("s1")
    assert loaded is not None
    assert loaded.last_entity["ticker"] == "600519"
    store.update("s1", memory={"current_entity": "贵州茅台"})
    loaded2 = store.get("s1")
    assert loaded2.last_entity["name"] == "贵州茅台"
