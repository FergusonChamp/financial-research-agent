"""报告可回答性：规则启发式 + 可选 LLM 语义裁判。"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from financial_agent.prompts import QUALITY_GATE_PROMPT

_FOCUS_KEYWORDS: dict[str, tuple[str, ...]] = {
    "competition": ("竞争", "格局", "市占", "对手", "同业", "份额"),
    "business_quality": ("经营质量", "业务结构", "护城河", "核心竞争力", "品牌"),
    "growth": ("增长", "成长", "CAGR", "营收增速", "同比"),
    "profitability": ("盈利", "毛利", "净利", "利润率", "ROE", "margin"),
    "valuation": ("估值", "PE", "PB", "市盈", "市净", "投资价值"),
    "risk": ("风险", "不利", "诉讼", "违规", "减值"),
    "financials": ("财务", "营收", "年报", "利润", "资产"),
    "bank_metrics": ("不良", "资本充足", "净息差", "拨备"),
    "peer_comparison": ("对比", "比较", "对标", "同业"),
}


@dataclass
class AnswerabilityResult:
    answered: bool
    unanswered_aspects: list[str] = field(default_factory=list)
    suggested_retrieval_goals: list[str] = field(default_factory=list)
    reason: str = ""
    source: str = "rules"  # rules | llm | llm_fallback_rules
    coverage: dict[str, Any] | None = None


def _infer_focus_from_query(query: str) -> list[str]:
    q = query or ""
    out: list[str] = []
    mapping = [
        ("competition", ("竞争", "格局", "市占")),
        ("business_quality", ("经营质量", "业务", "护城河")),
        ("growth", ("增长", "成长", "CAGR")),
        ("profitability", ("盈利", "毛利", "利润率", "ROE")),
        ("valuation", ("估值", "投资价值", "PE", "PB", "贵不")),
        ("risk", ("风险",)),
        ("bank_metrics", ("不良", "资本充足", "净息差")),
        ("peer_comparison", ("对比", "比较", "vs", "VS", "与")),
        ("financials", ("财务", "年报", "营收")),
    ]
    for focus, keys in mapping:
        if any(k in q for k in keys):
            out.append(focus)
    return out or ["general"]


def _build_corpus(
    report: dict[str, Any] | None,
    evidence: list[dict[str, Any]] | None,
    calculations: list[dict[str, Any]] | None,
) -> str:
    parts: list[str] = []
    if report:
        parts.append(str(report.get("title") or ""))
        parts.append(str(report.get("executive_summary") or ""))
        for lim in report.get("limitations") or []:
            parts.append(str(lim))
        for sec in report.get("sections") or []:
            if isinstance(sec, dict):
                parts.append(str(sec.get("title") or ""))
                parts.append(str(sec.get("content") or ""))
            else:
                parts.append(str(sec))
        for ua in report.get("unanswered_aspects") or []:
            parts.append(str(ua))
    for ev in evidence or []:
        parts.append(str(ev.get("document") or ""))
        parts.append(str(ev.get("content") or "")[:400])
    for calc in calculations or []:
        parts.append(str(calc.get("metric") or ""))
        parts.append(str(calc.get("formula") or ""))
    return " ".join(parts)


def _suggest_goal(focus: str, query: str) -> str:
    templates = {
        "competition": "补充检索行业竞争格局、市占率与主要对手比较",
        "business_quality": "补充检索经营质量、业务结构与核心竞争力材料",
        "growth": "补充收入/利润增长与驱动因素相关材料与序列",
        "profitability": "补充盈利能力、毛利率/净利率相关材料",
        "valuation": "补充估值水平、PE/PB 与同业比较材料",
        "risk": "补充主要风险因素与不利事项披露",
        "financials": "补充关键财务摘要与经营数据",
        "bank_metrics": "补充银行监管指标（不良/资本充足/净息差）",
        "peer_comparison": "为每个对比公司分别补充财务摘要并计算可比指标",
        "general": "围绕用户问题补充针对性检索",
    }
    base = templates.get(focus, templates["general"])
    q = (query or "").strip()
    return f"{base}（问题：{q[:80]}）" if q else base


def _coverage_aspects(coverage: dict[str, Any] | None) -> list[str]:
    if not coverage:
        return []
    payload = coverage.get("coverage") if isinstance(coverage.get("coverage"), dict) else coverage
    if payload.get("complete", True):
        return []
    metric_focus = {
        "revenue_growth": "growth",
        "cagr": "growth",
        "margin": "profitability",
        "net_margin": "profitability",
        "gross_margin": "profitability",
        "roe": "profitability",
        "pe": "valuation",
        "pb": "valuation",
        "npl_ratio": "bank_metrics",
        "capital_adequacy": "bank_metrics",
        "nim": "bank_metrics",
        "provision_coverage": "bank_metrics",
    }
    out: list[str] = []
    for item in coverage.get("missing_fields") or []:
        if not isinstance(item, dict):
            continue
        code = str(item.get("code") or "")
        metric = str(item.get("metric") or "")
        if code == "missing_peer":
            aspect = "peer_comparison"
        elif metric and metric in metric_focus:
            aspect = metric_focus[metric]
        elif code == "missing_source" and not metric:
            # 裸 missing_source 不升格为 general，避免 Gate 误杀已有实质答案
            continue
        else:
            continue
        if aspect not in out:
            out.append(aspect)
    return out


def assess_answerability(
    query: str,
    intent: dict[str, Any] | None = None,
    report: dict[str, Any] | None = None,
    evidence: list[dict[str, Any]] | None = None,
    calculations: list[dict[str, Any]] | None = None,
    llm_unanswered: list[str] | None = None,
    coverage: dict[str, Any] | None = None,
) -> AnswerabilityResult:
    """检查报告+证据是否覆盖 intent.focus_areas / 用户问题焦点。"""
    intent = intent or {}
    focus_areas = list(intent.get("focus_areas") or [])
    if not focus_areas:
        focus_areas = _infer_focus_from_query(query)

    corpus = _build_corpus(report, evidence, calculations).lower()
    unanswered: list[str] = []
    suggestions: list[str] = []

    # 报告显式声明的缺口优先
    for item in llm_unanswered or []:
        text = str(item).strip()
        if text and text not in unanswered:
            unanswered.append(text)

    for aspect in _coverage_aspects(coverage):
        if aspect not in unanswered:
            unanswered.append(aspect)
            suggestions.append(_suggest_goal(aspect, query))

    for focus in focus_areas:
        if focus == "general":
            continue
        if focus == "peer_comparison" or intent.get("kind") == "peer_comparison":
            peers = list(intent.get("compare_entities") or [])
            missing_peers: list[str] = []
            for peer in peers:
                if not isinstance(peer, dict):
                    continue
                name = str(peer.get("name") or "").strip()
                ticker = str(peer.get("ticker") or "").strip()
                hit = False
                for ev in evidence or []:
                    meta = dict(ev.get("metadata") or {})
                    blob = (
                        str(ev.get("content") or "")
                        + str(meta.get("company") or "")
                        + str(meta.get("ticker") or "")
                    )
                    if (name and name in blob) or (ticker and ticker in blob):
                        hit = True
                        break
                if name and name in corpus:
                    hit = True
                if not hit and name:
                    missing_peers.append(name)
            if missing_peers or (
                focus == "peer_comparison"
                and not any(p.get("name") for p in peers if isinstance(p, dict))
            ):
                if "peer_comparison" not in unanswered:
                    unanswered.append("peer_comparison")
                suggestions.append("为每个对比公司分别补充财务摘要并计算可比指标")
            continue

        keys = _FOCUS_KEYWORDS.get(focus) or (focus,)
        if not any(k.lower() in corpus for k in keys):
            if focus not in unanswered:
                unanswered.append(focus)
            suggestions.append(_suggest_goal(focus, query))

    # 财务/估值类焦点：有 calculations，或 facts/证据已含关键比率/估值即可
    need_calc = {"profitability", "financials", "growth", "valuation", "peer_comparison"}
    fact_corpus = " ".join(
        str(x)
        for x in (
            [c.get("metric") for c in (calculations or []) if isinstance(c, dict)]
            + [
                str((e.get("metadata") or {}).get(k) or "")
                for e in (evidence or [])
                if isinstance(e, dict)
                for k in (
                    "gross_margin",
                    "net_margin",
                    "roe",
                    "pe",
                    "pb",
                    "price",
                )
            ]
        )
    ).lower()
    has_numeric_signal = bool(calculations or []) or any(
        k in fact_corpus
        for k in (
            "gross_margin",
            "net_margin",
            "roe",
            "pe",
            "pb",
            "毛利率",
            "净利率",
        )
    ) or any(
        isinstance(e, dict)
        and any(
            (e.get("metadata") or {}).get(k) is not None
            for k in ("gross_margin", "net_margin", "roe", "pe", "pb", "price")
        )
        for e in (evidence or [])
    )
    if any(f in need_calc for f in focus_areas) and not has_numeric_signal:
        for f in focus_areas:
            if f in need_calc and f not in unanswered:
                unanswered.append(f)
                suggestions.append(_suggest_goal(f, query))

    answered = not unanswered
    if answered:
        reason = "question_covered"
    else:
        reason = "unanswered:" + ",".join(unanswered)
    return AnswerabilityResult(
        answered=answered,
        unanswered_aspects=unanswered,
        suggested_retrieval_goals=list(dict.fromkeys(suggestions)),
        reason=reason,
        source="rules",
        coverage=coverage,
    )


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
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        raise ValueError("模型输出中未找到 JSON 对象")
    data = json.loads(m.group(0))
    if not isinstance(data, dict):
        raise ValueError("JSON 根节点必须是 object")
    return data


_TRANSPORT_MARKERS = (
    "403",
    "429",
    "forbidden",
    "rate limit",
    "too many requests",
    "timeout",
    "timed out",
    "connection",
    "temporarily unavailable",
    "service unavailable",
    "502",
    "503",
    "504",
)


def _is_llm_transport_error(exc: BaseException) -> bool:
    text = str(exc).lower()
    return any(m in text for m in _TRANSPORT_MARKERS)


def _has_research_substance(
    *,
    report: dict[str, Any] | None,
    evidence: list[dict[str, Any]] | None,
    calculations: list[dict[str, Any]] | None,
    intent: dict[str, Any] | None,
) -> bool:
    """判断是否已有足够实质结果，可在 Gate LLM 不可用时软通过。"""
    if not evidence:
        return False
    if not report:
        return False
    sections = report.get("sections") or []
    summary = str(report.get("executive_summary") or "").strip()
    if not sections and len(summary) < 20:
        return False
    focus = list((intent or {}).get("focus_areas") or [])
    need_calc = {"profitability", "financials", "growth", "valuation", "peer_comparison"}
    if any(f in need_calc for f in focus):
        if calculations:
            return True
        return any(
            isinstance(e, dict)
            and any(
                (e.get("metadata") or {}).get(k) is not None
                for k in ("gross_margin", "net_margin", "roe", "pe", "pb", "price")
            )
            for e in evidence
        )
    # 定性焦点（risk 等）：有证据 + 报告正文即可
    return True


def _soften_transport_fallback(
    fallback: AnswerabilityResult,
    *,
    exc: BaseException,
    report: dict[str, Any] | None,
    evidence: list[dict[str, Any]] | None,
    calculations: list[dict[str, Any]] | None,
    intent: dict[str, Any] | None,
) -> AnswerabilityResult:
    """Gate LLM 传输失败时：有实质结果则 answered=true，缺口仅作 limitations。"""
    if not _is_llm_transport_error(exc):
        fallback.reason = f"llm_fallback:{exc};{fallback.reason}"
        fallback.source = "llm_fallback_rules"
        return fallback
    if not _has_research_substance(
        report=report,
        evidence=evidence,
        calculations=calculations,
        intent=intent,
    ):
        fallback.reason = f"llm_fallback:{exc};{fallback.reason}"
        fallback.source = "llm_fallback_rules"
        return fallback
    # 保留规则缺口供 limitations，但不再否决 pass
    soft_aspects = [
        a
        for a in fallback.unanswered_aspects
        if a not in {"general"} and "missing_source" not in str(a)
    ]
    return AnswerabilityResult(
        answered=True,
        unanswered_aspects=soft_aspects,
        suggested_retrieval_goals=[],
        reason=f"llm_unavailable_soft_pass:{exc};substance_present",
        source="llm_unavailable_soft",
        coverage=fallback.coverage,
    )


async def assess_answerability_with_llm(
    *,
    model_router: Any,
    model_alias: str = "chat.default",
    query: str,
    intent: dict[str, Any] | None = None,
    report: dict[str, Any] | None = None,
    evidence: list[dict[str, Any]] | None = None,
    calculations: list[dict[str, Any]] | None = None,
    llm_unanswered: list[str] | None = None,
    coverage: dict[str, Any] | None = None,
    context_prompt: str,
) -> AnswerabilityResult:
    """LLM 阅读 query+report 判断是否回答；失败回退规则。"""
    fallback = assess_answerability(
        query=query,
        intent=intent,
        report=report,
        evidence=evidence,
        calculations=calculations,
        llm_unanswered=llm_unanswered,
        coverage=coverage,
    )
    if model_router is None:
        fallback.source = "rules"
        return fallback

    messages = QUALITY_GATE_PROMPT.messages_from_text(context_prompt)
    try:
        result = await model_router.achat(model_alias, messages)
        content = ""
        if hasattr(result, "message") and result.message is not None:
            content = result.message.content or ""
        elif isinstance(result, dict):
            content = str(result.get("content") or result.get("text") or "")
        else:
            content = str(result)
        data = _extract_json(content)
        answered = bool(data.get("answered"))
        aspects = [str(x).strip() for x in (data.get("unanswered_aspects") or []) if str(x).strip()]
        goals = [
            str(x).strip()
            for x in (data.get("suggested_retrieval_goals") or [])
            if str(x).strip()
        ]
        # 若 LLM 判未回答但未给缺口，用规则缺口补齐
        if not answered and not aspects:
            aspects = list(fallback.unanswered_aspects) or ["general"]
        if not answered and not goals:
            goals = list(fallback.suggested_retrieval_goals) or [
                _suggest_goal(a, query) for a in aspects
            ]
        # 语义优先：LLM 判 answered=true 时不再被 coverage 强制翻盘；
        # 仅在 LLM 未回答时用 coverage 补齐缺口侧面。
        coverage_aspects = _coverage_aspects(coverage)
        if answered:
            aspects, goals = [], []
        elif coverage_aspects:
            aspects = list(dict.fromkeys([*aspects, *coverage_aspects]))
            goals = list(
                dict.fromkeys([*goals, *(_suggest_goal(a, query) for a in aspects)])
            )
        return AnswerabilityResult(
            answered=answered,
            unanswered_aspects=aspects,
            suggested_retrieval_goals=list(dict.fromkeys(goals)),
            reason=str(
                data.get("reason")
                or ("question_covered" if answered else "llm_gap")
            ),
            source="llm",
            coverage=coverage,
        )
    except Exception as exc:  # noqa: BLE001
        return _soften_transport_fallback(
            fallback,
            exc=exc,
            report=report,
            evidence=evidence,
            calculations=calculations,
            intent=intent,
        )