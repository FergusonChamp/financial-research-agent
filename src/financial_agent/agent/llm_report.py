"""基于已提供 Context 的 LLM 报告生成。"""

from __future__ import annotations

import json
import re
from datetime import date
from typing import Any

from financial_agent.agent.report import generate_report
from financial_agent.agent.report_grounding import coerce_sections, ground_report_body
from financial_agent.evidence.schemas import (
    CalculationResult,
    Claim,
    Evidence,
    ReportSection,
    ResearchPlan,
    ResearchReport,
)
from financial_agent.llm.traced_router import reset_llm_node, set_llm_node
from financial_agent.prompts import REPORT_PROMPT


def _extract_json(text: str) -> dict[str, Any]:
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        raise ValueError("模型输出中未找到 JSON 对象")
    data = json.loads(match.group(0))
    if not isinstance(data, dict):
        raise ValueError("JSON 根节点必须是 object")
    return data


def _needs_calculations(intent: dict[str, Any] | None, user_query: str) -> bool:
    focus = list((intent or {}).get("focus_areas") or [])
    need = {"growth", "profitability", "financials", "valuation", "peer_comparison"}
    if any(focus_item in need for focus_item in focus):
        return True
    query = user_query or ""
    return any(k in query for k in ("盈利", "增长", "估值", "财务", "利润", "营收", "对比"))


async def generate_llm_report(
    *,
    model_router: Any,
    model_alias: str,
    plan: ResearchPlan,
    claims: list[Claim],
    evidence: list[Evidence],
    calculations: list[CalculationResult],
    context_prompt: str,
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
    """用 Policy-Driven Context 生成报告；数据不足时回退模板。"""
    task_status = dict(task_status or {})
    limitations = list(limitations or [])
    analysis_signals = list(analysis_signals or [])
    scenarios = list(scenarios or [])
    research_drivers = list(research_drivers or [])
    require_calc = _needs_calculations(intent, user_query)
    proc = research_procedure or getattr(plan, "research_procedure", None) or {}

    if not evidence or (require_calc and not calculations):
        return generate_report(
            plan=plan,
            claims=claims,
            evidence=evidence,
            calculations=calculations,
            limitations=limitations,
            task_status=task_status,
            user_query=user_query,
            intent=intent,
            research_procedure=proc if isinstance(proc, dict) else None,
            analysis_signals=analysis_signals,
            scenarios=scenarios,
            research_thesis=research_thesis,
            counter_check=counter_check,
            research_drivers=research_drivers,
        )

    base = generate_report(
        plan=plan,
        claims=claims,
        evidence=evidence,
        calculations=calculations,
        limitations=limitations,
        task_status=task_status,
        user_query=user_query,
        intent=intent,
        research_procedure=proc if isinstance(proc, dict) else None,
        analysis_signals=analysis_signals,
        scenarios=scenarios,
        research_thesis=research_thesis,
        counter_check=counter_check,
        research_drivers=research_drivers,
    )
    messages = REPORT_PROMPT.messages_from_text(context_prompt)
    token = set_llm_node("generate_report")
    try:
        result = await model_router.achat(model_alias, messages)
    finally:
        reset_llm_node(token)

    content = ""
    if hasattr(result, "message") and result.message is not None:
        content = result.message.content or ""
    elif isinstance(result, dict):
        content = str(result.get("content") or result.get("text") or "")
    else:
        content = str(result)
    data = _extract_json(content)

    sections = list(data.get("sections") or base.sections)
    claim_ids = {claim.id for claim in claims}
    normalized_sections: list[ReportSection] = []
    for index, section in enumerate(sections):
        if isinstance(section, ReportSection):
            raw_claims = section.claims
            title = section.title
            body = section.content
            kind = section.kind
        elif isinstance(section, dict):
            raw_claims = section.get("claims") or []
            title = str(section.get("title") or "章节")
            body = str(section.get("content") or "")
            kind = section.get("kind")
        else:
            raw_claims = []
            title = "章节"
            body = str(section)
            kind = None
        ids = [str(value) for value in raw_claims if str(value) in claim_ids]
        slug = re.sub(r"\W+", "_", title.lower()).strip("_") or f"sec_{index}"
        normalized_sections.append(
            ReportSection(
                id=slug,
                title=title,
                content=body,
                claims=ids,
                kind=kind,
            )
        )

    # LLM 常省略结构化分析层：补回模板中的信号/研究逻辑/情景章节
    if normalized_sections:
        present_ids = {s.id for s in normalized_sections}
        present_titles = {s.title for s in normalized_sections}
        for sec in base.sections:
            if sec.id not in {
                "analysis_signals",
                "research_drivers",
                "research_thesis",
                "scenarios",
            }:
                continue
            if sec.id in present_ids or sec.title in present_titles:
                continue
            normalized_sections.append(sec)

    unanswered = [
        str(value).strip()
        for value in (data.get("unanswered_aspects") or base.unanswered_aspects or [])
        if str(value).strip()
    ]
    report = ResearchReport(
        title=str(data.get("title") or base.title),
        entity=plan.entity,
        period=plan.period,
        executive_summary=str(
            data.get("executive_summary") or base.executive_summary
        ),
        sections=normalized_sections or coerce_sections(list(base.sections)),
        claims=claims,
        evidence_ids=[item.id for item in evidence],
        calculation_ids=[item.id for item in calculations],
        limitations=list(data.get("limitations") or limitations),
        unanswered_aspects=unanswered,
        as_of_date=date.today().isoformat(),
        status=base.status,
        degradation_reasons=list(base.degradation_reasons),
        confidence=base.confidence,
        confidence_breakdown=base.confidence_breakdown,
        trends=list(base.trends),
        valuation_comparisons=list(base.valuation_comparisons),
    )
    grounded, grounded_claims = ground_report_body(
        report,
        claims=claims,
        calculations=calculations,
        evidence=evidence,
    )
    grounded.claims = grounded_claims
    return grounded
