"""引用、数字来源及计算一致性校验。"""

from __future__ import annotations

import re

from financial_agent.evidence.schemas import (
    CalculationResult,
    Claim,
    Evidence,
    VerificationIssue,
    VerificationResult,
)

_NUM_RE = re.compile(
    r"(?<![\w.])(\d+(?:\.\d+)?)\s*(%|x|倍|亿元|万元|元)?", re.IGNORECASE
)
_SOFT_CODES = frozenset(
    {
        "period_mismatch",
        "semantic_citation_weak",
        "unit_mismatch",
        "currency_mismatch",
        "source_stale_or_invalid",
        "financial_fact_incomplete",
        "valuation_incomplete",
    }
)


def _issue(
    code: str,
    message: str,
    *,
    claim_id: str | None = None,
    retryable: bool = False,
    suggested_task_id: str | None = None,
    severity: str = "error",
) -> VerificationIssue:
    return VerificationIssue(
        code=code,
        message=message,
        claim_id=claim_id,
        retryable=retryable,
        suggested_task_id=suggested_task_id,
        severity=severity,
    )


def verify_claims(
    claims: list[Claim],
    evidence: list[Evidence],
    calculations: list[CalculationResult],
    *,
    period: str | None = None,
    task_status: dict[str, str] | None = None,
    warnings: list[str] | None = None,
    require_calculations: bool = True,
) -> VerificationResult:
    """验证 Claim 的证据、计算链接及数字一致性。"""
    evidence_ids = {item.id for item in evidence}
    calc_by_id = {calc.id: calc for calc in calculations}
    statuses = dict(task_status or {})
    warning_list = list(warnings or [])
    issues: list[VerificationIssue] = []

    if not evidence:
        issues.append(
            _issue(
                "no_evidence",
                "Evidence Ledger 为空",
                suggested_task_id="financial_report",
            )
        )
    retrieval_failed = any(
        status == "failed"
        and (
            "report" in task_id
            or "retriev" in task_id
            or task_id.endswith("_retrieval")
            or "research" in task_id
        )
        for task_id, status in statuses.items()
    ) or any(
        "retrieval_empty" in warning or "retrieval_failed" in warning
        for warning in warning_list
    )
    if retrieval_failed or (
        not evidence and any(status == "failed" for status in statuses.values())
    ):
        issues.append(
            _issue(
                "retrieval_failed",
                "检索任务失败或未返回证据",
                suggested_task_id="financial_report",
            )
        )

    financial_failed = any(
        status == "failed"
        and ("metric" in task_id or ("financial" in task_id and "valuation" not in task_id))
        for task_id, status in statuses.items()
    )
    unsupported = any("unsupported_metric" in warning for warning in warning_list)
    bank_gap_only = any(
        "bank_metrics_unavailable" in warning for warning in warning_list
    ) and bool(claims)
    if require_calculations and (
        (evidence and not calculations) or financial_failed
    ) and not calculations and not bank_gap_only:
        code = "unsupported_metric" if unsupported else "insufficient_financial_series"
        message = (
            "计划指标不受支持，需回退到标准财务指标重算"
            if unsupported
            else "有 Evidence 但未生成 Calculation，可重试标准财务指标"
        )
        issues.append(
            _issue(
                code,
                message,
                retryable=bool(evidence),
                suggested_task_id="financial_metrics",
            )
        )

    valuation_failed = any(
        status == "failed" and "valuation" in task_id
        for task_id, status in statuses.items()
    )
    if valuation_failed and not any(
        (calc.metric or "").lower() in {"pe", "pb"} for calc in calculations
    ):
        issues.append(
            _issue(
                "valuation_incomplete",
                "估值任务失败，报告将以降级方式返回",
                suggested_task_id="valuation",
                severity="warning",
            )
        )
    if not claims and evidence:
        issues.append(
            _issue(
                "no_claims",
                "报告未产生任何 Claim",
                retryable=True,
                suggested_task_id="financial_report",
            )
        )

    for claim in claims:
        missing = [eid for eid in claim.evidence_ids if eid not in evidence_ids]
        if missing:
            issues.append(
                _issue(
                    "missing_evidence",
                    f"Claim {claim.id} 引用了不存在的 Evidence: {missing}",
                    claim_id=claim.id,
                    retryable=True,
                    suggested_task_id="financial_report",
                )
            )
        if not claim.evidence_ids and not claim.calculation_ids:
            issues.append(
                _issue(
                    "ungrounded_claim",
                    f"Claim {claim.id} 缺少 evidence/calculation",
                    claim_id=claim.id,
                    retryable=True,
                    suggested_task_id="financial_report",
                )
            )
        if claim.claim_type == "numeric":
            if not claim.calculation_ids:
                issues.append(
                    _issue(
                        "numeric_without_calculation",
                        f"数字 Claim {claim.id} 未关联 Calculation",
                        claim_id=claim.id,
                        retryable=True,
                        suggested_task_id="financial_metrics",
                    )
                )
            for calc_id in claim.calculation_ids:
                calc = calc_by_id.get(calc_id)
                if calc is None:
                    issues.append(
                        _issue(
                            "missing_calculation",
                            f"Claim {claim.id} 引用了不存在的 Calculation: {calc_id}",
                            claim_id=claim.id,
                            retryable=True,
                            suggested_task_id="financial_metrics",
                        )
                    )
                    continue
                # Claim 工厂产物：文本由 calc 直接渲染，跳过模糊抽数比对
                factory_sourced = str((claim.metadata or {}).get("source") or "") in {
                    "calculation",
                    "fact",
                }
                if not factory_sourced and not _claim_matches_calculation(
                    claim.text, calc
                ):
                    issues.append(
                        _issue(
                            "numeric_mismatch",
                            f"Claim {claim.id} 数字与 Calculation {calc_id} 不一致",
                            claim_id=claim.id,
                        )
                    )
                if (
                    period
                    and calc.period
                    and (calc.metric or "").lower() not in {"pe", "pb"}
                    and not _period_compatible(period, str(calc.period))
                ):
                    issues.append(
                        _issue(
                            "period_mismatch",
                            f"Claim {claim.id} 期间 {calc.period} 与分析期 {period} 不一致",
                            claim_id=claim.id,
                            severity="warning",
                        )
                    )
        elif claim.evidence_ids and not _semantic_citation_holds(claim, evidence):
            issues.append(
                _issue(
                    "semantic_citation_weak",
                    f"Claim {claim.id} 与引用 Evidence 语义重叠不足",
                    claim_id=claim.id,
                    severity="warning",
                )
            )

    for calc in calculations:
        recomputed = _recompute_calculation(calc)
        if recomputed is not None and abs(recomputed - float(calc.value)) > max(
            0.01, abs(float(calc.value)) * 0.02
        ):
            issues.append(
                _issue(
                    "formula_recompute_mismatch",
                    f"Calculation {calc.id} 重算值 {recomputed} 与记录值 {calc.value} 不一致",
                    retryable=True,
                    suggested_task_id="financial_metrics",
                )
            )
        unit_issue = _unit_currency_issue(calc)
        if unit_issue:
            issues.append(unit_issue)
        if not calc.source_evidence_ids:
            issues.append(
                _issue(
                    "calculation_without_evidence",
                    f"Calculation {calc.id} 缺少 source_evidence_ids",
                    retryable=True,
                    suggested_task_id="financial_metrics",
                )
            )
        else:
            stale_issue = _stale_source_issue(calc, evidence)
            if stale_issue:
                issues.append(stale_issue)

    fact_issue = _financial_fact_completeness(evidence)
    if fact_issue:
        issues.append(fact_issue)
    for item in issues:
        if item.code in _SOFT_CODES:
            item.severity = "warning"
            item.retryable = False
    hard = [item for item in issues if item.severity != "warning"]
    return VerificationResult(
        passed=not hard,
        issues=issues,
        retryable_task_ids=sorted(
            {
                item.suggested_task_id
                for item in hard
                if item.retryable and item.suggested_task_id
            }
        ),
        warning_codes=sorted(
            {item.code for item in issues if item.severity == "warning"}
        ),
    )


def _years_from_period(label: str | None) -> set[int]:
    return {int(year) for year in re.findall(r"(20\d{2})", str(label or ""))}


def _period_compatible(analysis_period: str, calc_period: str) -> bool:
    analysis_years = _years_from_period(analysis_period)
    calc_years = _years_from_period(calc_period)
    if not analysis_years or not calc_years or analysis_years & calc_years:
        return True
    if len(calc_years) == 1 and len(analysis_years) >= 2:
        year = next(iter(calc_years))
        return min(analysis_years) <= year <= max(analysis_years)
    if len(analysis_years) == 1 and len(calc_years) >= 2:
        year = next(iter(analysis_years))
        return min(calc_years) <= year <= max(calc_years)
    return analysis_period in calc_period or calc_period in analysis_period


def _claim_matches_calculation(text: str, calc: CalculationResult) -> bool:
    value = float(calc.value)
    candidates = {
        round(value, 4),
        round(value, 2),
        round(value * 100, 2),
        round(value * 100, 1),
        round(value * 100, 0),
    }
    # 去掉“期间 2022-2024”中的年份，避免误抽导致比对失败
    scrubbed = re.sub(r"（期间[^）]*）|\(期间[^)]*\)", "", text or "")
    scrubbed = re.sub(r"\b20\d{2}\b", "", scrubbed)
    for match in _NUM_RE.finditer(scrubbed):
        number = float(match.group(1))
        if any(
            abs(number - candidate) <= max(0.05, abs(candidate) * 0.02)
            for candidate in candidates
        ):
            return True
    return False


def _semantic_citation_holds(claim: Claim, evidence: list[Evidence]) -> bool:
    tokens = [
        token
        for token in re.split(r"[\s,，。；;：、]+", (claim.text or "").lower())
        if len(token) >= 2 and not token.replace(".", "", 1).isdigit()
    ]
    if len(tokens) < 4:
        return True
    by_id = {item.id: item for item in evidence}
    return any(
        token in f"{item.document} {item.content}".lower()
        for evidence_id in claim.evidence_ids
        if (item := by_id.get(evidence_id))
        for token in tokens[:12]
    )


def _recompute_calculation(calc: CalculationResult) -> float | None:
    from financial_agent.tools.financial_calculator import (
        cagr,
        margin,
        pb_ratio,
        pe_ratio,
        revenue_growth,
    )

    metric = (calc.metric or "").lower()
    inputs = dict(calc.inputs or {})
    try:
        if metric == "revenue_growth":
            return revenue_growth(float(inputs["current"]), float(inputs["previous"]))
        if metric == "cagr":
            return cagr(
                float(inputs["start_value"]),
                float(inputs["end_value"]),
                float(inputs["years"]),
            )
        if metric in {"margin", "gross_margin", "net_margin", "roe", "roa", "debt_ratio"}:
            return margin(float(inputs["numerator"]), float(inputs["denominator"]))
        if metric == "pe":
            return pe_ratio(float(inputs["price"]), float(inputs["eps"]))
        if metric == "pb":
            return pb_ratio(
                float(inputs["price"]), float(inputs["book_value_per_share"])
            )
    except (KeyError, TypeError, ValueError):
        return None
    return None


def _unit_currency_issue(calc: CalculationResult) -> VerificationIssue | None:
    metric = (calc.metric or "").lower()
    unit = (calc.unit or "").lower()
    if metric in {"pe", "pb"} and unit not in {"", "x", "倍"}:
        return _issue(
            "unit_mismatch",
            f"Calculation {calc.id} 单位 {calc.unit} 与估值倍数不匹配",
            severity="warning",
        )
    ratio_metrics = {
        "revenue_growth", "cagr", "margin", "gross_margin", "net_margin",
        "roe", "roa", "debt_ratio",
    }
    if metric in ratio_metrics and unit not in {"", "ratio", "%", "percent"}:
        return _issue(
            "unit_mismatch",
            f"Calculation {calc.id} 单位 {calc.unit} 与比率类指标不匹配",
            severity="warning",
        )
    if calc.currency and str(calc.currency).upper() not in {"CNY", "RMB", "人民币"}:
        return _issue(
            "currency_mismatch",
            f"Calculation {calc.id} 币种 {calc.currency} 与 A 股默认 CNY 不匹配",
            severity="warning",
        )
    return None


def _stale_source_issue(
    calc: CalculationResult, evidence: list[Evidence]
) -> VerificationIssue | None:
    by_id = {item.id: item for item in evidence}
    for evidence_id in calc.source_evidence_ids:
        item = by_id.get(evidence_id)
        if item is None:
            continue
        fetched = (item.metadata or {}).get("fetched_at") or item.date
        if fetched and str(fetched)[:4].isdigit() and int(str(fetched)[:4]) > 2100:
            return _issue(
                "source_stale_or_invalid",
                f"Calculation {calc.id} 来源时间异常: {fetched}",
                severity="warning",
            )
    return None


def _financial_fact_completeness(
    evidence: list[Evidence],
) -> VerificationIssue | None:
    annual = [
        item
        for item in evidence
        if (item.metadata or {}).get("document_type") == "annual_report"
        or "财务" in (item.document or "")
    ]
    if not annual:
        return None
    if any(
        (item.metadata or {}).get("revenue") is not None
        or (item.metadata or {}).get("net_profit") is not None
        or "营业收入" in (item.content or "")
        or "净利润" in (item.content or "")
        for item in annual
    ):
        return None
    return _issue(
        "financial_fact_incomplete",
        "年报/财务 Evidence 缺少营收或净利润等核心字段",
        retryable=True,
        suggested_task_id="financial_report",
        severity="warning",
    )
