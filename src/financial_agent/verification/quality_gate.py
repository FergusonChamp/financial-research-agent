"""Quality Gate：验证失败重试 + 问题可回答时 replan。"""

from __future__ import annotations

from dataclasses import dataclass

from financial_agent.evidence.schemas import VerificationResult
from financial_agent.executor.policy import DEFAULT_MAX_PLAN_RETRIES


@dataclass
class GateDecision:
    action: str  # pass | retry | replan | limited_answer | failed
    retry_task_ids: list[str]
    reason: str


def decide_quality_gate(
    verification: VerificationResult,
    *,
    retry_count: int,
    max_retries: int = DEFAULT_MAX_PLAN_RETRIES,
    force_fail: bool = False,
    answerable: bool = True,
    replan_count: int = 0,
    max_replans: int = 2,
    no_progress: bool = False,
) -> GateDecision:
    if force_fail:
        return GateDecision(
            action="failed",
            retry_task_ids=[],
            reason="hard_fail_no_evidence_or_entity",
        )

    # 缺口无进展：提前 limited，避免空转烧 LLM
    if not answerable and no_progress and replan_count > 0:
        return GateDecision(
            action="limited_answer",
            retry_task_ids=[],
            reason="replan_no_progress",
        )

    # 问题未覆盖：优先 replan（保留已有证据）
    if not answerable and replan_count < max_replans:
        return GateDecision(
            action="replan",
            retry_task_ids=[],
            reason="answerability_gap",
        )

    hard_issues = [
        i
        for i in (verification.issues or [])
        if getattr(i, "severity", "error") != "warning"
    ]
    soft_only = bool(verification.issues) and not hard_issues and verification.passed

    if verification.passed and answerable:
        return GateDecision(
            action="pass",
            retry_task_ids=[],
            reason="verification_passed_with_warnings" if soft_only else "verification_passed",
        )

    retryable = list(verification.retryable_task_ids)
    if retryable and retry_count < max_retries:
        return GateDecision(
            action="retry",
            retry_task_ids=retryable,
            reason="retryable_verification_issues",
        )

    # 验证过了但问题仍未覆盖且 replan 用尽 → limited
    if not answerable:
        return GateDecision(
            action="limited_answer",
            retry_task_ids=[],
            reason="answerability_unresolved",
        )

    # 仅有硬错误且不可重试 → failed；若 verification.passed（仅警告）不应到此
    if verification.passed:
        return GateDecision(
            action="pass",
            retry_task_ids=[],
            reason="verification_passed_soft",
        )

    return GateDecision(
        action="failed",
        retry_task_ids=[],
        reason="non_retryable_or_limit_reached",
    )
