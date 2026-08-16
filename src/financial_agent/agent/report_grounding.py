"""报告正文数字 Grounding：扫描未绑定数字并降级删除。"""

from __future__ import annotations

import re
from typing import Any
from uuid import uuid4

from financial_agent.evidence.schemas import (
    CalculationResult,
    Claim,
    ReportSection,
    ResearchReport,
)

_NUM_RE = re.compile(
    r"(?<![\w.])(\d+(?:\.\d+)?)\s*(%|x|倍|亿元|万元|元)?",
    re.IGNORECASE,
)


def _allowed_numbers(
    claims: list[Claim],
    calculations: list[CalculationResult],
    *,
    evidence: list[Any] | None = None,
    facts: list[Any] | None = None,
) -> set[float]:
    allowed: set[float] = set()
    for calc in calculations:
        allowed.add(round(float(calc.value), 4))
        allowed.add(round(float(calc.value) * 100.0, 2))
        for v in (calc.inputs or {}).values():
            if isinstance(v, (int, float)):
                allowed.add(round(float(v), 4))
    for claim in claims:
        for m in _NUM_RE.finditer(claim.text or ""):
            try:
                allowed.add(round(float(m.group(1)), 4))
            except ValueError:
                continue
    numeric_meta_keys = (
        "revenue",
        "net_profit",
        "gross_profit",
        "equity",
        "total_assets",
        "total_liabilities",
        "operating_cash_flow",
        "investing_cash_flow",
        "eps",
        "book_value_per_share",
        "price",
        "gross_margin",
        "roe",
        "roa",
    )
    for item in evidence or []:
        meta = dict(getattr(item, "metadata", None) or {})
        if isinstance(item, dict):
            meta = dict(item.get("metadata") or {})
        for key in numeric_meta_keys:
            if meta.get(key) is None:
                continue
            try:
                allowed.add(round(float(meta[key]), 4))
            except (TypeError, ValueError):
                continue
    for fact in facts or []:
        payload = fact.model_dump() if hasattr(fact, "model_dump") else dict(fact or {})
        if payload.get("value") is None:
            continue
        try:
            value = float(payload["value"])
        except (TypeError, ValueError):
            continue
        allowed.add(round(value, 4))
        allowed.add(round(value * 100.0, 2))
    for y in range(2000, 2036):
        allowed.add(float(y))
    return allowed


def _number_grounded(num: float, allowed: set[float]) -> bool:
    for cand in allowed:
        if abs(num - cand) <= max(0.05, abs(cand) * 0.01):
            return True
    return False


def _match_calc(num: float, calculations: list[CalculationResult]) -> CalculationResult | None:
    for calc in calculations:
        if abs(num - float(calc.value)) <= max(0.05, abs(float(calc.value)) * 0.01):
            return calc
        if abs(num - float(calc.value) * 100.0) <= 0.05:
            return calc
    return None


def _scrub_ungrounded(text: str, allowed: set[float]) -> tuple[str, list[str]]:
    removed: list[str] = []

    def repl(match: re.Match[str]) -> str:
        try:
            num = float(match.group(1))
        except ValueError:
            return match.group(0)
        if _number_grounded(num, allowed):
            return match.group(0)
        removed.append(match.group(0).strip())
        return "[未绑定数字已删除]"

    return _NUM_RE.sub(repl, text or ""), removed


def _map_body_numbers_to_claims(
    *,
    title: str,
    content: str,
    calculations: list[CalculationResult],
    existing_calc_ids: set[str],
) -> list[Claim]:
    """将正文中可匹配 Calculation 的数字映射为 Claim（每个 calc 最多一次）。"""
    out: list[Claim] = []
    seen: set[str] = set()
    for m in _NUM_RE.finditer(content or ""):
        try:
            num = float(m.group(1))
        except ValueError:
            continue
        calc = _match_calc(num, calculations)
        if calc is None or calc.id in existing_calc_ids or calc.id in seen:
            continue
        seen.add(calc.id)
        out.append(
            Claim(
                id=f"claim_body_{uuid4().hex[:8]}",
                text=f"{title}: {calc.metric}={calc.value}{calc.unit or ''}",
                evidence_ids=list(calc.source_evidence_ids),
                calculation_ids=[calc.id],
                confidence=0.7,
                claim_type="numeric",
            )
        )
    return out


def ground_report_body(
    report: ResearchReport,
    *,
    claims: list[Claim],
    calculations: list[CalculationResult],
    evidence: list[Any] | None = None,
    facts: list[Any] | None = None,
) -> tuple[ResearchReport, list[Claim]]:
    """扫描 executive_summary/sections 数字；未绑定则删除并可能导致 degraded。"""
    allowed = _allowed_numbers(
        claims, calculations, evidence=evidence, facts=facts
    )
    existing_calc_ids = {
        cid for c in claims for cid in (c.calculation_ids or [])
    }
    new_claims = list(claims)
    scrubbed_any = False

    summary, removed = _scrub_ungrounded(report.executive_summary, allowed)
    if removed:
        scrubbed_any = True
    for c in _map_body_numbers_to_claims(
        title="执行摘要",
        content=summary,
        calculations=calculations,
        existing_calc_ids=existing_calc_ids,
    ):
        new_claims.append(c)
        existing_calc_ids.update(c.calculation_ids)

    sections: list[ReportSection] = []
    for sec in report.sections:
        if isinstance(sec, ReportSection):
            content, title, claim_ids = sec.content, sec.title, list(sec.claims)
            kind, sid = sec.kind, sec.id
        else:
            data = dict(sec)  # type: ignore[arg-type]
            content = str(data.get("content") or "")
            title = str(data.get("title") or "章节")
            claim_ids = [str(x) for x in (data.get("claims") or [])]
            kind = data.get("kind")
            sid = data.get("id")
        cleaned, rem = _scrub_ungrounded(content, allowed)
        if rem:
            scrubbed_any = True
        for c in _map_body_numbers_to_claims(
            title=title,
            content=cleaned,
            calculations=calculations,
            existing_calc_ids=existing_calc_ids,
        ):
            new_claims.append(c)
            claim_ids.append(c.id)
            existing_calc_ids.update(c.calculation_ids)
        sections.append(
            ReportSection(
                id=sid,
                title=title,
                content=cleaned,
                claims=claim_ids,
                kind=kind,
            )
        )

    degradation = list(report.degradation_reasons)
    status = report.status
    limitations = list(report.limitations)
    confidence = report.confidence
    if scrubbed_any:
        degradation.append("ungrounded_numbers_scrubbed")
        limitations.append("正文存在未绑定数字，已删除或报告降级")
        status = "degraded"
        confidence = min(float(report.confidence or 0), 0.4)

    updated = report.model_copy(
        update={
            "executive_summary": summary,
            "sections": sections,
            "claims": new_claims,
            "status": status,
            "degradation_reasons": degradation,
            "limitations": limitations,
            "confidence": confidence,
        }
    )
    return updated, new_claims


def coerce_sections(sections: list[Any]) -> list[ReportSection]:
    out: list[ReportSection] = []
    for sec in sections:
        if isinstance(sec, ReportSection):
            out.append(sec)
        elif isinstance(sec, dict):
            out.append(ReportSection.model_validate(sec))
        else:
            out.append(ReportSection(title=str(sec)))
    return out
