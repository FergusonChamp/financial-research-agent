"""引用验证测试。"""

from __future__ import annotations

from financial_agent.evidence.schemas import CalculationResult, Claim, Evidence
from financial_agent.verification.citation import verify_claims
from financial_agent.verification.quality_gate import decide_quality_gate


def test_verify_grounded_numeric_claim():
    evidence = [
        Evidence(
            id="e1",
            source="s",
            document="d",
            content="revenue data",
            period="2024",
        )
    ]
    calc = CalculationResult(
        id="c1",
        metric="revenue_growth",
        inputs={"current": 120, "previous": 100},
        formula="(c-p)/p",
        value=0.2,
        unit="ratio",
        period="2023-2024",
        source_evidence_ids=["e1"],
    )
    claims = [
        Claim(
            id="cl1",
            text="贵州茅台的 revenue_growth 为 20.00%（期间2023-2024",
            evidence_ids=["e1"],
            calculation_ids=["c1"],
            claim_type="numeric",
        )
    ]
    result = verify_claims(claims, evidence, [calc], period="2021-2024")
    assert result.passed


def test_wrong_number_fails_and_gate_retries():
    evidence = [
        Evidence(id="e1", source="s", document="d", content="x", period="2024")
    ]
    calc = CalculationResult(
        id="c1",
        metric="revenue_growth",
        inputs={"current": 120, "previous": 100},
        formula="(c-p)/p",
        value=0.2,
        unit="ratio",
        period="2023-2024",
        source_evidence_ids=["e1"],
    )
    claims = [
        Claim(
            id="cl1",
            text="Revenue increased 50%",
            evidence_ids=["e1"],
            calculation_ids=["c1"],
            claim_type="numeric",
        )
    ]
    verification = verify_claims(claims, evidence, [calc], period="2021-2024")
    assert not verification.passed
    assert any(i.code == "numeric_mismatch" for i in verification.issues)
    # numeric_mismatch 不可重试 → failed（禁止伪通过 pass）
    decision = decide_quality_gate(verification, retry_count=0, max_retries=2)
    assert decision.action == "failed"


def test_quality_gate_retries_then_limits():
    from financial_agent.evidence.schemas import VerificationIssue, VerificationResult

    verification = VerificationResult(
        passed=False,
        issues=[
            VerificationIssue(
                code="missing_evidence",
                message="x",
                retryable=True,
                suggested_task_id="financial_report",
            )
        ],
        retryable_task_ids=["financial_report"],
    )
    d1 = decide_quality_gate(verification, retry_count=0, max_retries=2)
    assert d1.action == "retry"
    d2 = decide_quality_gate(verification, retry_count=2, max_retries=2)
    assert d2.action == "failed"
