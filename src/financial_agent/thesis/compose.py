"""由 Signal + Driver + Annotation 拼装研究逻辑与 Thesis Stress Test。"""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from financial_agent.evidence.schemas import AnalysisSignal, ResearchDriver
from financial_agent.thesis.schema import CounterCheck, ResearchThesis

_FORBIDDEN = ("买入", "卖出", "看多", "看空", "目标价", "强烈推荐")


def _sig_map(signals: list[AnalysisSignal] | list[dict[str, Any]]) -> dict[str, AnalysisSignal]:
    out: dict[str, AnalysisSignal] = {}
    for s in signals or []:
        if isinstance(s, AnalysisSignal):
            out[s.name] = s
        elif isinstance(s, dict):
            try:
                obj = AnalysisSignal.model_validate(s)
                out[obj.name] = obj
            except Exception:  # noqa: BLE001
                continue
    return out


def _parse_drivers(
    drivers: list[ResearchDriver] | list[dict[str, Any]] | None,
) -> list[ResearchDriver]:
    out: list[ResearchDriver] = []
    for d in drivers or []:
        if isinstance(d, ResearchDriver):
            out.append(d)
        elif isinstance(d, dict):
            try:
                out.append(ResearchDriver.model_validate(d))
            except Exception:  # noqa: BLE001
                continue
    return out


def _scrub(text: str) -> str:
    for w in _FORBIDDEN:
        text = text.replace(w, "")
    return text.strip()


def compose_research_thesis(
    *,
    signals: list[Any] | None = None,
    annotations: list[dict[str, Any]] | None = None,
    facts: list[dict[str, Any]] | None = None,
    focus_areas: list[str] | None = None,
    research_drivers: list[Any] | None = None,
    signal_limitations: list[str] | None = None,
    qualitative_gaps: list[dict[str, Any]] | None = None,
) -> tuple[ResearchThesis | None, CounterCheck]:
    """规则骨架 Thesis Stress Test；无信号且无标注/驱动时返回 None thesis。"""
    by_name = _sig_map(list(signals or []))
    anns = [a for a in (annotations or []) if isinstance(a, dict)]
    drivers = _parse_drivers(research_drivers)
    focus = [str(f).lower() for f in (focus_areas or []) if f]

    if not by_name and not anns and not drivers:
        return None, CounterCheck(unresolved=["no_signals_or_annotations"])

    parts: list[str] = []
    supporting_points: list[str] = []
    risks: list[str] = []
    sig_ids: list[str] = []
    ev_ids: list[str] = []
    fact_ids: list[str] = []

    growth = by_name.get("growth_rate")
    quality = by_name.get("growth_quality")
    margin = by_name.get("margin_trend")
    roe = by_name.get("roe_level")
    valuation = by_name.get("valuation_level")
    risk_cov = by_name.get("risk_coverage")

    if growth:
        sig_ids.append(growth.id)
        parts.append(f"收入增长水平为{growth.label}")
        supporting_points.append(f"增长信号：收入增长水平为{growth.label}")
        risks.extend(growth.risks)
    if quality:
        sig_ids.append(quality.id)
        parts.append(f"增长质量为{quality.label}")
        supporting_points.append(f"增长质量信号为{quality.label}")
        if "margin_pressure" in (quality.drivers + quality.risks):
            parts.append("增长更多由规模扩张驱动，需关注盈利恢复")
        risks.extend(quality.risks)
    if margin:
        sig_ids.append(margin.id)
        parts.append(f"利润率趋势{margin.label}")
        supporting_points.append(f"利润率趋势为{margin.label}")
        risks.extend(margin.risks)
    if roe:
        sig_ids.append(roe.id)
        parts.append(f"ROE水平为{roe.label}")
        supporting_points.append(f"ROE水平为{roe.label}")
    if valuation:
        sig_ids.append(valuation.id)
        parts.append(f"估值相对档位为{valuation.label}（非买卖建议）")
        supporting_points.append(f"估值档位为{valuation.label}")
        risks.extend(valuation.risks)
    if risk_cov:
        sig_ids.append(risk_cov.id)
        if risk_cov.label == "insufficient":
            parts.append("风险信息披露仍不充分")
            risks.append("risk_disclosure_thin")
        else:
            parts.append("风险主题已有一定披露覆盖")
            supporting_points.append("风险主题已有一定披露覆盖")

    # Driver 因果句进入 statement
    for d in drivers[:5]:
        if d.mechanism:
            parts.append(d.mechanism)
        if d.impact:
            parts.append(f"影响：{d.impact}")
        if d.confidence >= 0.6 and d.mechanism:
            supporting_points.append(f"[{d.driver}] {d.mechanism}")
        for eid in d.evidence_ids:
            if eid:
                ev_ids.append(str(eid))

    high_anns = [a for a in anns if str(a.get("relevance") or "") == "high"]
    for a in high_anns[:4]:
        eid = str(a.get("evidence_id") or "")
        if eid:
            ev_ids.append(eid)
        for tag in a.get("supports") or []:
            supporting_points.append(f"证据标签支持「{tag}」")
            parts.append(f"证据标签支持「{tag}」")

    for f in (facts or [])[:3]:
        if isinstance(f, dict) and f.get("fact_id"):
            fact_ids.append(str(f["fact_id"]))

    if not parts:
        parts.append("现有信号与标注尚不足以形成清晰研究逻辑")

    statement = _scrub("；".join(parts) + "。")
    conf = 0.55
    if growth and quality:
        conf = 0.7
    if drivers:
        conf = max(conf, min(0.75, 0.5 + 0.05 * len(drivers)))
    if risk_cov and risk_cov.label == "insufficient":
        conf = min(conf, 0.5)
    if focus and not (set(focus) & {"growth", "profitability", "valuation", "risk"}):
        conf = min(conf, 0.6)

    # Counter / Stress Test
    challenges: list[str] = []
    falsifiers: list[str] = []
    goals: list[str] = []
    key_unknowns: list[str] = []
    validation_questions: list[str] = []

    for a in anns:
        if str(a.get("stance") or "") == "contradicts":
            falsifiers.append(
                f"证据 {a.get('evidence_id')} 含承压/风险表述（topic={a.get('research_topic')}）"
            )
    if quality and quality.label in {"medium", "low"}:
        challenges.append("增长质量未达高位，存在利润跟不上收入的可能")
    if margin and margin.label == "deteriorating":
        challenges.append("利润率走弱可能削弱扩张叙事")
        goals.append("检索竞争加剧或成本上升相关披露")
        validation_questions.append("利润率走弱主要来自成本上升还是价格/竞争承压？")
    if risk_cov and risk_cov.label == "insufficient":
        challenges.append("关键风险信息覆盖不足，研究逻辑存在盲区")
        goals.append("检索监管处罚与重大风险提示")
        key_unknowns.append("重大风险与监管处罚披露是否充分可验证")
        validation_questions.append("是否存在可验证的监管处罚或重大风险提示披露？")

    for d in drivers:
        if d.driver in {
            "pricing_pressure",
            "cost_increase",
            "volume_over_profit",
            "information_gap",
            "multiple_compression_risk",
        }:
            challenges.append(f"驱动「{d.driver}」可能削弱当前增长/盈利叙事：{d.impact or d.mechanism}")
        if d.driver == "information_gap":
            key_unknowns.append(d.impact or "关键信息缺口尚未闭合")
        if d.driver in {"pricing_pressure", "cost_increase"} and not any(
            "利润率走弱" in q for q in validation_questions
        ):
            validation_questions.append(
                "利润率变化能否被成本或竞争披露交叉验证？"
            )
        if d.driver == "volume_over_profit":
            validation_questions.append("盈利增速能否在后续期间跟上收入扩张？")
            key_unknowns.append("规模扩张能否转化为可持续盈利改善")

    for lim in signal_limitations or []:
        key_unknowns.append(f"信号缺口：{lim}")
        validation_questions.append(f"如何补齐分析信号缺口「{lim}」所需证据？")

    for gap in qualitative_gaps or []:
        if not isinstance(gap, dict):
            continue
        topic = str(gap.get("topic") or gap.get("metric") or "").strip()
        code = str(gap.get("code") or gap.get("reason") or "")
        if code == "qualitative_topic_uncovered" or topic:
            key_unknowns.append(f"定性主题未充分覆盖：{topic or code}")
            if topic == "risk" or "risk" in topic:
                validation_questions.append("风险/监管主题是否有足够实质披露？")
            elif topic == "competition":
                validation_questions.append("竞争格局与份额变化是否有可核对证据？")
            elif topic in {"business_quality", "business"}:
                validation_questions.append("商业模式与业务质量论据是否充分？")

    counter_args = list(dict.fromkeys(falsifiers + challenges))
    if not counter_args:
        counter_args = ["未检索到有效反例"]
        goals.append("补充可能削弱当前研究逻辑的反面证据")
        key_unknowns.append("缺少可证伪当前研究逻辑的反面证据")
        validation_questions.append("哪些披露或数据变化会推翻当前研究逻辑？")

    if not key_unknowns and risk_cov is None and "risk" in focus:
        key_unknowns.append("风险覆盖信号缺失")
        validation_questions.append("风险主题证据覆盖是否足以支撑研究结论？")

    # Counter → retrieval goals from validation questions
    for q in validation_questions[:4]:
        goals.append(q)

    open_qs = list(dict.fromkeys(validation_questions))[:6]
    unknowns = list(dict.fromkeys(key_unknowns))[:6]

    thesis = ResearchThesis(
        id=f"thesis_{uuid4().hex[:10]}",
        statement=statement,
        supporting_signal_ids=list(dict.fromkeys(sig_ids)),
        supporting_evidence_ids=list(dict.fromkeys(ev_ids)),
        supporting_fact_ids=list(dict.fromkeys(fact_ids)),
        supporting_points=list(dict.fromkeys(supporting_points))[:8],
        risks=list(dict.fromkeys(risks + [c for c in challenges if c]))[:8],
        confidence=conf,
        counter_arguments=list(dict.fromkeys(counter_args))[:6],
        key_unknowns=unknowns,
        validation_questions=open_qs,
        method="rule_v1",
        metadata={
            "not_investment_advice": True,
            "focus_areas": focus,
            "open_research_questions": open_qs,
            "driver_ids": [d.id for d in drivers],
        },
    )
    counter = CounterCheck(
        challenges=list(dict.fromkeys(challenges))[:6],
        falsifiers=list(dict.fromkeys(falsifiers))[:6],
        unresolved=[] if falsifiers or challenges else ["no_counter_evidence"],
        suggested_retrieval_goals=list(dict.fromkeys(goals))[:8],
        metadata={"method": "rule_v1", "validation_questions": open_qs},
    )
    return thesis, counter


__all__ = ["compose_research_thesis"]
