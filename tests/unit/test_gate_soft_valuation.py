"""估值失败与 document_type 列表过滤不应硬失败。"""

from __future__ import annotations

from financial_agent.evidence.schemas import (
    CalculationResult,
    Claim,
    Evidence,
)
from financial_agent.retrieval.ashare_runtime import _apply_metadata_filters
from financial_agent.verification.citation import verify_claims
from financial_agent.verification.quality_gate import decide_quality_gate


def test_valuation_task_failed_is_soft_when_other_calcs_exist():
    evidence = [
        Evidence(
            id="e1",
            source="s",
            document="年报",
            content="营收 100",
            period="2024",
            metadata={"document_type": "annual_report", "provider": "akshare"},
        )
    ]
    calc = CalculationResult(
        id="c1",
        metric="margin",
        inputs={"gross": 90, "revenue": 100},
        formula="g/r",
        value=0.9,
        unit="ratio",
        period="2024",
        source_evidence_ids=["e1"],
    )
    claims = [
        Claim(
            id="cl1",
            text="毛利率 90.00%",
            evidence_ids=["e1"],
            calculation_ids=["c1"],
            claim_type="numeric",
        )
    ]
    result = verify_claims(
        claims,
        evidence,
        [calc],
        period="2021-2024",
        task_status={"valuation": "failed", "financial_metrics": "succeeded"},
        require_calculations=True,
    )
    assert result.passed
    assert "valuation_incomplete" in (result.warning_codes or [])
    decision = decide_quality_gate(result, retry_count=0, answerable=True)
    assert decision.action in {"pass", "limited_answer"}


def test_document_type_list_filter_keeps_annual_report():
    evidence = [
        Evidence(
            id="e1",
            source="akshare://x",
            document="摘要",
            content="营收",
            metadata={"document_type": "annual_report", "provider": "akshare"},
        ),
        Evidence(
            id="e2",
            source="cninfo://x",
            document="标题",
            content="其他",
            metadata={"document_type": "announcement", "provider": "cninfo"},
        ),
        Evidence(
            id="e3",
            source="web",
            document="杂讯",
            content="无关",
            metadata={"document_type": "news", "provider": "web"},
        ),
    ]
    filtered = _apply_metadata_filters(
        evidence,
        {"document_type": ["annual_report", "announcement"]},
    )
    ids = {e.id for e in filtered}
    assert ids == {"e1", "e2"}
