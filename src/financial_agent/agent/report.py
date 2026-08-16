"""研究报告生成、渲染与置信度解释。"""

from __future__ import annotations

from datetime import date
from typing import Any

from financial_agent.evidence.schemas import (
    CalculationResult,
    Claim,
    ConfidenceBreakdown,
    Evidence,
    FinancialTrend,
    FinancialTrendPoint,
    ReportSection,
    ResearchPlan,
    ResearchReport,
    ValuationComparison,
)


def _procedure_dict(
    research_procedure: dict[str, Any] | None,
    plan: ResearchPlan,
) -> dict[str, Any]:
    if isinstance(research_procedure, dict) and research_procedure.get("steps"):
        return research_procedure
    proc = getattr(plan, "research_procedure", None) or {}
    return dict(proc) if isinstance(proc, dict) else {}


def _kind_for_step(step_id: str) -> str:
    sid = (step_id or "").lower()
    if "valuation" in sid:
        return "valuation"
    if "risk" in sid:
        return "risk"
    if any(k in sid for k in ("profit", "growth", "financial", "quality", "margin")):
        return "financial"
    if any(k in sid for k in ("competition", "peer", "business", "difference")):
        return "competition"
    return "conclusion"


def _claims_for_step(
    step: dict[str, Any],
    claims: list[Claim],
) -> list[Claim]:
    sid = str(step.get("id") or "")
    stamped = [
        c for c in claims if (c.metadata or {}).get("procedure_step_id") == sid
    ]
    if stamped:
        return stamped
    # fallback：numeric claim.metric ∈ step.input_requirements
    reqs = set(step.get("input_requirements") or [])
    if not reqs:
        return []
    return [
        c
        for c in claims
        if c.claim_type == "numeric"
        and str((c.metadata or {}).get("metric") or "") in reqs
    ]


def _build_procedure_sections(
    *,
    proc: dict[str, Any],
    claims: list[Claim],
    evidence: list[Evidence],
    calculations: list[CalculationResult],
    question_answer: str,
    numeric_claims: list[Claim],
    text_claims: list[Claim],
) -> list[ReportSection]:
    steps = list(proc.get("steps") or [])
    by_id = {
        str(s.get("id")): s for s in steps if isinstance(s, dict) and s.get("id")
    }
    order = list(proc.get("execution_order") or list(by_id.keys()))
    sections: list[ReportSection] = [
        ReportSection(
            id="answer",
            title="问题回答",
            kind="answer",
            claims=[claim.id for claim in (numeric_claims + text_claims)[:6]],
            content=question_answer,
        )
    ]
    for sid in order:
        step = by_id.get(sid)
        if not step:
            continue
        if str(step.get("status") or "") in {"unsupported", "blocked"}:
            continue
        step_claims = _claims_for_step(step, claims)
        step_calcs = [
            c
            for c in calculations
            if (c.metadata or {}).get("procedure_step_id") == sid
        ]
        kind = _kind_for_step(sid)
        section = ReportSection(
            id=sid,
            title=str(step.get("name") or sid),
            kind=kind,
            claims=[c.id for c in step_claims],
            content=_join_claim_texts(step_claims, keywords=())
            or f"步骤 {sid} 暂无结构化结论。",
        )
        if kind == "financial" and step_calcs:
            section.trends = _build_trends(step_calcs, evidence)
        if kind == "valuation":
            section.valuation = _build_valuation_comparisons(
                step_calcs or calculations, evidence, step_claims
            )
        sections.append(section)
    return sections


def generate_report(
    *,
    plan: ResearchPlan,
    claims: list[Claim],
    evidence: list[Evidence],
    calculations: list[CalculationResult],
    limitations: list[str] | None = None,
    task_status: dict[str, str] | None = None,
    user_query: str = "",
    intent: dict[str, Any] | None = None,
    research_procedure: dict[str, Any] | None = None,
    analysis_signals: list[dict[str, Any]] | None = None,
    scenarios: list[dict[str, Any]] | None = None,
    research_thesis: dict[str, Any] | None = None,
    counter_check: dict[str, Any] | None = None,
    research_drivers: list[dict[str, Any]] | None = None,
) -> ResearchReport:
    """从已验证的 Claim、Evidence、Calculation 与 AnalysisSignal 生成结构化报告。"""
    statuses = dict(task_status or {})
    limitations = list(limitations or [])
    focus = list((intent or {}).get("focus_areas") or [])
    analysis_signals = list(analysis_signals or [])
    scenarios = list(scenarios or [])
    research_drivers = list(research_drivers or [])
    research_thesis = research_thesis if isinstance(research_thesis, dict) else None
    counter_check = counter_check if isinstance(counter_check, dict) else None
    require_calculations = bool(
        {"growth", "profitability", "financials", "valuation"} & set(focus)
    )
    degradation: list[str] = []
    if any(status == "failed" for status in statuses.values()):
        degradation.append("task_failed")
    if any(status == "skipped" for status in statuses.values()):
        degradation.append("dependent_tasks_skipped")
    if not evidence:
        degradation.append("no_evidence")
        limitations.append("retrieval_empty: 未获取到相关 Evidence")
    if require_calculations and not calculations:
        degradation.append("no_calculations")
    status = "degraded" if degradation else "complete"
    confidence_breakdown = explain_confidence(
        evidence=evidence,
        calculations=calculations,
        claims=claims,
        task_status=statuses,
        status=status,
        require_calculations=require_calculations,
    )
    unanswered = _infer_unanswered(
        focus=focus,
        evidence=evidence,
        calculations=calculations,
        claims=claims,
        user_query=user_query,
    )
    entity = plan.entity
    if status == "degraded" and not evidence:
        reasons = degradation + limitations[:3]
        sections = [
            ReportSection(
                id="answer",
                title="问题回答",
                kind="answer",
                claims=[],
                content="当前证据不足，无法形成可靠投资结论。请补充可解析的公司与可检索材料后重试。",
            ),
            ReportSection(
                id="gaps",
                title="数据缺口",
                kind="risk",
                claims=[],
                content="\n".join(f"- {item}" for item in reasons),
            ),
            ReportSection(
                id="steps",
                title="已执行步骤",
                kind="conclusion",
                claims=[],
                content="\n".join(
                    f"- {task_id}: {task_status}"
                    for task_id, task_status in sorted(statuses.items())
                )
                or "- 无任务状态",
            ),
        ]
        return ResearchReport(
            title=f"{entity} 研究摘要（Degraded）",
            entity=entity,
            period=plan.period,
            executive_summary=(
                f"针对问题「{user_query or entity}」未能完成研究：证据不足，"
                f"报告为 degraded，不构成投资结论。原因：{'; '.join(reasons)}"
            ),
            sections=sections,
            claims=claims,
            evidence_ids=[],
            calculation_ids=[],
            limitations=limitations,
            unanswered_aspects=list(unanswered),
            as_of_date=date.today().isoformat(),
            status=status,
            degradation_reasons=degradation,
            confidence=0.0,
            confidence_breakdown=confidence_breakdown,
        )

    numeric_claims = [claim for claim in claims if claim.claim_type == "numeric"]
    analytical_claims = [claim for claim in claims if claim.claim_type == "analytical"]
    text_claims = [
        claim
        for claim in claims
        if claim.claim_type not in {"numeric", "analytical"}
    ]
    # 摘要优先引用分析信号句，避免只播报“收入保持增长”
    summary_claims = (analytical_claims[:4] + numeric_claims[:4] + text_claims[:2])[:6]
    answer_text = "；".join(claim.text for claim in summary_claims) or "现有证据未形成明确结论。"
    question_answer = f"针对问题「{user_query or f'分析{entity}'}」：{answer_text}"
    if unanswered:
        question_answer += f" 尚未充分覆盖：{', '.join(unanswered)}。"
    executive_summary = question_answer
    if status == "degraded":
        executive_summary += " 报告因部分任务失败或数据缺口而降级。"
    executive_summary += " 本报告不构成买卖建议。"

    trends = _build_trends(calculations, evidence)
    valuation = _build_valuation_comparisons(calculations, evidence, claims)
    proc = _procedure_dict(research_procedure, plan)
    if proc.get("steps"):
        sections = _build_procedure_sections(
            proc=proc,
            claims=claims,
            evidence=evidence,
            calculations=calculations,
            question_answer=question_answer,
            numeric_claims=numeric_claims,
            text_claims=text_claims,
        )
    else:
        sections = [
            ReportSection(
                id="answer",
                title="问题回答",
                kind="answer",
                claims=[claim.id for claim in summary_claims],
                content=question_answer,
            )
        ]
        if {"financials", "growth", "profitability"} & set(focus) or numeric_claims:
            keywords = ("growth", "cagr", "margin", "增长", "利润", "盈利")
            sections.append(
                ReportSection(
                    id="financial",
                    title="财务与盈利",
                    kind="financial",
                    claims=[
                        claim.id
                        for claim in numeric_claims
                        if any(key in claim.text for key in keywords)
                    ],
                    content=_join_claim_texts(numeric_claims, keywords=keywords),
                    trends=trends,
                )
            )
        if "valuation" in focus:
            sections.append(
                ReportSection(
                    id="valuation",
                    title="估值分析",
                    kind="valuation",
                    claims=[
                        claim.id
                        for claim in numeric_claims
                        if any(key in claim.text for key in ("PE", "PB", "估值"))
                    ],
                    content=_join_claim_texts(
                        numeric_claims, keywords=("PE", "PB", "估值")
                    ),
                    valuation=valuation,
                )
            )
        if {"competition", "business_quality", "risk"} & set(focus) or text_claims:
            sections.append(
                ReportSection(
                    id="competition",
                    title="业务与竞争证据",
                    kind="competition",
                    claims=[claim.id for claim in text_claims[:5]],
                    content=_join_claim_texts(text_claims[:5], keywords=()),
                )
            )
    analysis_section = _build_analysis_section(analytical_claims, analysis_signals)
    if analysis_section is not None:
        sections.append(analysis_section)
    driver_section = _build_driver_section(research_drivers)
    if driver_section is not None:
        sections.append(driver_section)
    thesis_section = _build_thesis_section(research_thesis, counter_check)
    if thesis_section is not None:
        sections.append(thesis_section)
    scenario_section = _build_scenario_section(scenarios)
    if scenario_section is not None:
        sections.append(scenario_section)
    return ResearchReport(
        title=f"{entity} 研究摘要",
        entity=entity,
        period=plan.period,
        executive_summary=executive_summary,
        sections=sections,
        claims=claims,
        evidence_ids=[item.id for item in evidence],
        calculation_ids=[calc.id for calc in calculations],
        limitations=limitations,
        unanswered_aspects=unanswered,
        as_of_date=date.today().isoformat(),
        status=status,
        degradation_reasons=degradation,
        confidence=confidence_breakdown.score,
        confidence_breakdown=confidence_breakdown,
        trends=trends,
        valuation_comparisons=valuation,
    )


def render_final_answer(report: ResearchReport, *, limited: bool = False) -> str:
    lines = [
        f"# {report.title}",
        "",
        f"研究对象：{report.entity}",
        f"分析期间：{report.period or 'N/A'}",
        f"数据截止日期：{report.as_of_date or 'N/A'}",
        f"报告状态：{report.status}",
        "",
        "## 执行摘要",
        report.executive_summary,
        "",
    ]
    for section in report.sections:
        content = (
            (section.content or "").strip()
            if isinstance(section, ReportSection)
            else str(section.get("content") or "").strip()
        )
        title = (
            section.title
            if isinstance(section, ReportSection)
            else str(section.get("title") or "章节")
        )
        if content:
            lines.extend([f"## {title}", content, ""])
    if report.claims:
        lines.append("## 关键结论与依据")
        for claim in report.claims:
            lines.append(
                f"- {claim.text} [evidence={','.join(claim.evidence_ids) or '-'}; "
                f"calc={','.join(claim.calculation_ids) or '-'}]"
            )
    if report.unanswered_aspects:
        lines.extend(["", "## 未充分覆盖的问题侧面"])
        lines.extend(f"- {item}" for item in report.unanswered_aspects)
    if report.limitations or report.degradation_reasons or limited or report.status == "degraded":
        lines.extend(["", "## 限制与数据缺口"])
        lines.extend(f"- degradation:{item}" for item in report.degradation_reasons)
        lines.extend(f"- {item}" for item in report.limitations)
        if limited and not report.limitations:
            lines.append("- 验证未完全通过，结论可能不完整。")
    lines.extend(
        [
            "",
            "## 引用清单",
            f"- Evidence 数：{len(report.evidence_ids)}",
            f"- Calculation 数：{len(report.calculation_ids)}",
        ]
    )
    return "\n".join(lines)


def _infer_unanswered(
    *,
    focus: list[str],
    evidence: list[Evidence],
    calculations: list[CalculationResult],
    claims: list[Claim],
    user_query: str,
) -> list[str]:
    del user_query
    corpus = " ".join(
        [*(claim.text for claim in claims), *((item.content or "")[:200] for item in evidence[:12]),
         *(calc.metric for calc in calculations)]
    ).lower()
    key_map = {
        "valuation": ("估值", "pe", "pb", "市盈"),
        "growth": ("增长", "成长", "cagr", "增"),
        "profitability": ("利润", "盈利", "margin", "净利率"),
        "competition": ("竞争", "格局", "市占", "对手"),
        "business_quality": ("经营质量", "业务", "护城", "竞争"),
        "risk": ("风险", "挑战"),
        "financials": ("收入", "营收", "财务", "净利润"),
    }
    unanswered = [
        area
        for area in focus
        if not any(key.lower() in corpus for key in key_map.get(area, (area,)))
        or (
            area in {"growth", "profitability", "financials", "valuation"}
            and not calculations
        )
    ]
    return list(dict.fromkeys(unanswered))


def _join_claim_texts(claims: list[Claim], *, keywords: tuple[str, ...]) -> str:
    selected = (
        [claim for claim in claims if any(key in claim.text for key in keywords)]
        if keywords
        else claims
    )
    return "\n".join(f"- {claim.text}" for claim in selected)


def _build_analysis_section(
    analytical_claims: list[Claim],
    analysis_signals: list[dict[str, Any]],
) -> ReportSection | None:
    if not analytical_claims and not analysis_signals:
        return None
    lines: list[str] = []
    for claim in analytical_claims:
        lines.append(f"- {claim.text}")
    if not lines:
        for raw in analysis_signals[:8]:
            if not isinstance(raw, dict):
                continue
            lines.append(
                f"- [{raw.get('domain')}/{raw.get('name')}] "
                f"label={raw.get('label')} drivers={','.join(raw.get('drivers') or [])}"
            )
    if not lines:
        return None
    lines.append("- 以上为研究信号视角，不构成买卖或目标价建议。")
    return ReportSection(
        id="analysis_signals",
        title="分析信号解读",
        kind="conclusion",
        claims=[c.id for c in analytical_claims],
        content="\n".join(lines),
    )


def _build_driver_section(
    research_drivers: list[dict[str, Any]],
) -> ReportSection | None:
    if not research_drivers:
        return None
    lines = ["以下为研究驱动解释链（Driver→Mechanism→Impact），非点预测。"]
    for raw in research_drivers[:8]:
        if not isinstance(raw, dict):
            continue
        driver = raw.get("driver") or "unknown"
        mech = raw.get("mechanism") or ""
        impact = raw.get("impact") or ""
        lines.append(f"### {driver}")
        if mech:
            lines.append(f"- 机制：{mech}")
        if impact:
            lines.append(f"- 影响：{impact}")
        eids = list(raw.get("evidence_ids") or [])[:4]
        if eids:
            joined = ", ".join(str(e) for e in eids)
            lines.append(f"- 关联证据：{joined}")
    lines.append("- 以上为研究解释，不构成买卖或目标价建议。")
    return ReportSection(
        id="research_drivers",
        title="研究驱动与机制",
        kind="conclusion",
        claims=[],
        content="\n".join(lines),
    )


def _build_thesis_section(
    research_thesis: dict[str, Any] | None,
    counter_check: dict[str, Any] | None,
) -> ReportSection | None:
    if not research_thesis:
        return None
    lines: list[str] = [
        f"- 研究逻辑：{research_thesis.get('statement') or '（未形成）'}",
    ]
    for pnt in list(research_thesis.get("supporting_points") or [])[:5]:
        lines.append(f"- 支持点：{pnt}")
    risks = list(research_thesis.get("risks") or [])[:5]
    for r in risks:
        lines.append(f"- 关注点：{r}")
    conf = research_thesis.get("confidence")
    if conf is not None:
        lines.append(f"- 置信度（研究内）：{conf}")
    counters = list((counter_check or {}).get("challenges") or [])[:4]
    falsifiers = list((counter_check or {}).get("falsifiers") or [])[:4]
    for c in counters:
        lines.append(f"- 反方挑战：{c}")
    for f in falsifiers:
        lines.append(f"- 潜在证伪：{f}")
    for ca in list(research_thesis.get("counter_arguments") or [])[:4]:
        if ca not in counters and ca not in falsifiers:
            lines.append(f"- 反方论点：{ca}")
    for u in list(research_thesis.get("key_unknowns") or [])[:5]:
        lines.append(f"- 关键未知：{u}")
    for q in list(research_thesis.get("validation_questions") or [])[:5]:
        lines.append(f"- 验证问题：{q}")
    lines.append("- 以上为研究逻辑归纳与压力测试，不构成买卖或目标价建议。")
    return ReportSection(
        id="research_thesis",
        title="研究逻辑与反方检查",
        kind="conclusion",
        claims=[],
        content="\n".join(lines),
    )


def _build_scenario_section(
    scenarios: list[dict[str, Any]],
) -> ReportSection | None:
    if not scenarios:
        return None
    name_zh = {"bull": "乐观情景", "base": "基准情景", "bear": "谨慎情景"}
    blocks: list[str] = [
        "以下为条件情景（区间假设），非点预测，亦不构成投资建议。"
    ]
    for raw in scenarios:
        if not isinstance(raw, dict):
            continue
        title = name_zh.get(str(raw.get("name") or ""), str(raw.get("name") or ""))
        horizon = raw.get("horizon") or "3y"
        metrics = raw.get("implied_metrics") or {}
        band = metrics.get("revenue_cagr_band") or "uncertain"
        assumptions = list(raw.get("assumptions") or [])[:4]
        drivers = list(raw.get("drivers") or [])[:5]
        risks = list(raw.get("risks") or [])[:4]
        evidence_ids = list(raw.get("evidence_ids") or [])[:4]
        blocks.append(f"### {title}（展望 {horizon}）")
        blocks.append(f"- 隐含收入 CAGR 区间：{band}")
        if drivers:
            blocks.append(f"- 驱动因素：{', '.join(str(d) for d in drivers)}")
        for a in assumptions:
            blocks.append(f"- 假设：{a}")
        for r in risks:
            blocks.append(f"- 风险标签：{r}")
        if evidence_ids:
            blocks.append(f"- 关联证据：{', '.join(str(e) for e in evidence_ids)}")
    return ReportSection(
        id="scenarios",
        title="情景展望",
        kind="conclusion",
        claims=[],
        content="\n".join(blocks),
    )


def explain_confidence(
    *,
    evidence: list[Evidence],
    calculations: list[CalculationResult],
    claims: list[Claim],
    task_status: dict[str, str],
    status: str,
    require_calculations: bool = True,
    verification_issues: int = 0,
) -> ConfidenceBreakdown:
    if not evidence:
        return ConfidenceBreakdown(level="Low", score=0.0, verification_severity=1.0)
    if require_calculations and not calculations:
        return ConfidenceBreakdown(
            evidence_relevance=0.3,
            data_completeness=0.2,
            calculation_coverage=0.0,
            verification_severity=0.5,
            score=0.0,
            level="Low",
        )
    grounded = sum(
        bool(claim.evidence_ids or claim.calculation_ids) for claim in claims
    )
    claim_score = grounded / len(claims) if claims else 0.0
    scores = [float(item.score or 0.5) for item in evidence]
    relevance = min(
        1.0,
        sum(scores) / len(scores)
        + (0.1 if any(item.page is not None for item in evidence) else 0.0),
    )
    completeness = min(
        1.0,
        0.4 * claim_score
        + 0.3 * bool(calculations)
        + 0.3 * len(evidence) / max(len(evidence), 4),
    )
    calculation_coverage = (
        1.0 if calculations else (0.6 if not require_calculations else 0.0)
    )
    failed = sum(status == "failed" for status in task_status.values())
    skipped = sum(status == "skipped" for status in task_status.values())
    task_score = max(
        0.0, 1.0 - (failed + 0.5 * skipped) / max(len(task_status), 1)
    )
    severity = min(1.0, verification_issues / 5.0)
    score = (
        0.30 * relevance
        + 0.25 * completeness
        + 0.25 * calculation_coverage
        + 0.20 * task_score
        - 0.25 * severity
    )
    if status == "degraded":
        score = min(score, 0.45)
    score = max(0.0, round(score, 4))
    return ConfidenceBreakdown(
        evidence_relevance=round(relevance, 4),
        data_completeness=round(completeness, 4),
        calculation_coverage=round(calculation_coverage, 4),
        verification_severity=round(severity, 4),
        score=score,
        level="High" if score >= 0.75 else ("Medium" if score >= 0.5 else "Low"),
    )


def _compute_confidence(
    *,
    evidence: list[Evidence],
    calculations: list[CalculationResult],
    claims: list[Claim],
    task_status: dict[str, str],
    status: str,
    require_calculations: bool = True,
) -> float:
    return explain_confidence(
        evidence=evidence,
        calculations=calculations,
        claims=claims,
        task_status=task_status,
        status=status,
        require_calculations=require_calculations,
    ).score


def _build_trends(
    calculations: list[CalculationResult], evidence: list[Evidence]
) -> list[FinancialTrend]:
    by_metric: dict[str, FinancialTrend] = {}
    for calc in calculations:
        trend = by_metric.setdefault(
            calc.metric,
            FinancialTrend(metric=calc.metric, points=[], calculation_ids=[], evidence_ids=[]),
        )
        trend.calculation_ids.append(calc.id)
        trend.evidence_ids.extend(calc.source_evidence_ids)
        trend.points.append(
            FinancialTrendPoint(
                period=str(calc.period or ""),
                value=float(calc.value),
                unit=calc.unit or "",
                calculation_id=calc.id,
                evidence_id=calc.source_evidence_ids[0] if calc.source_evidence_ids else None,
            )
        )
    for item in evidence:
        for metric in ("revenue", "net_profit"):
            value = (item.metadata or {}).get(metric)
            if value is None or not item.period:
                continue
            trend = by_metric.setdefault(
                metric,
                FinancialTrend(metric=metric, points=[], calculation_ids=[], evidence_ids=[]),
            )
            if any(point.period == str(item.period) for point in trend.points):
                continue
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                continue
            trend.evidence_ids.append(item.id)
            trend.points.append(
                FinancialTrendPoint(
                    period=str(item.period), value=numeric, unit="亿元", evidence_id=item.id
                )
            )
    for trend in by_metric.values():
        trend.points.sort(key=lambda point: point.period)
        trend.evidence_ids = sorted(set(trend.evidence_ids))
        trend.calculation_ids = sorted(set(trend.calculation_ids))
    return list(by_metric.values())


def _build_valuation_comparisons(
    calculations: list[CalculationResult],
    evidence: list[Evidence],
    claims: list[Claim],
) -> list[ValuationComparison]:
    del claims
    peer_pe = peer_pb = percentile = as_of = None
    source_ids: list[str] = []
    for item in evidence:
        metadata = item.metadata or {}
        if metadata.get("peer_pe") is not None:
            peer_pe, source_ids = float(metadata["peer_pe"]), source_ids + [item.id]
        if metadata.get("peer_pb") is not None:
            peer_pb, source_ids = float(metadata["peer_pb"]), source_ids + [item.id]
        if metadata.get("pe_percentile") is not None:
            percentile, source_ids = float(metadata["pe_percentile"]), source_ids + [item.id]
        if item.date:
            as_of = item.date
    return [
        ValuationComparison(
            metric=calc.metric,
            company_value=float(calc.value),
            peer_median=peer_pe if calc.metric == "pe" else peer_pb,
            percentile=percentile if calc.metric == "pe" else None,
            as_of_date=as_of,
            source_evidence_ids=sorted(set(source_ids + list(calc.source_evidence_ids))),
            calculation_ids=[calc.id],
        )
        for calc in calculations
        if calc.metric in {"pe", "pb"}
    ]
