"""Research Driver Layer：Signal → Driver → Mechanism → Impact（非预测）。"""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from financial_agent.evidence.schemas import AnalysisSignal, ResearchDriver

_FORBIDDEN = ("买入", "卖出", "看多", "看空", "目标价", "强烈推荐", "上涨", "下跌至")
_MIN_LLM_CHARS = 120


def _scrub(text: str) -> str:
    out = str(text or "")
    for w in _FORBIDDEN:
        out = out.replace(w, "")
    return out.strip()


def _parse_signals(
    signals: list[AnalysisSignal] | list[dict[str, Any]] | None,
) -> list[AnalysisSignal]:
    parsed: list[AnalysisSignal] = []
    for s in signals or []:
        if isinstance(s, AnalysisSignal):
            parsed.append(s)
        elif isinstance(s, dict):
            try:
                parsed.append(AnalysisSignal.model_validate(s))
            except Exception:  # noqa: BLE001
                continue
    return parsed


def _ev_ids_for_topics(
    annotations: list[dict[str, Any]] | None,
    topics: set[str],
    *,
    limit: int = 4,
) -> list[str]:
    ids: list[str] = []
    for a in annotations or []:
        if not isinstance(a, dict):
            continue
        topic = str(a.get("research_topic") or a.get("topic") or "").lower()
        supports = {str(x).lower() for x in (a.get("supports") or []) if x}
        if topic in topics or supports & topics or any(
            t in " ".join(supports) for t in topics
        ):
            eid = str(a.get("evidence_id") or "")
            if eid:
                ids.append(eid)
        # 冲突证据也可挂到承压类驱动
        if str(a.get("stance") or "") == "contradicts" and (
            topic in topics or "risk" in topics or "competition" in topics
        ):
            eid = str(a.get("evidence_id") or "")
            if eid:
                ids.append(eid)
    return list(dict.fromkeys(ids))[:limit]


def _make(
    *,
    signal: AnalysisSignal | None,
    signal_name: str,
    driver: str,
    mechanism: str,
    impact: str,
    evidence_ids: list[str] | None = None,
    confidence: float = 0.55,
) -> ResearchDriver:
    return ResearchDriver(
        id=f"drv_{uuid4().hex[:10]}",
        signal_id=signal.id if signal else None,
        signal_name=signal_name or (signal.name if signal else ""),
        driver=driver,
        mechanism=_scrub(mechanism),
        impact=_scrub(impact),
        evidence_ids=list(evidence_ids or []),
        confidence=confidence,
        method="rule_v1",
        metadata={"not_investment_advice": True},
    )


def build_research_drivers(
    *,
    signals: list[Any] | None = None,
    annotations: list[dict[str, Any]] | None = None,
    signal_limitations: list[str] | None = None,
) -> list[ResearchDriver]:
    """规则主路径：由 Signal/Annotation 推断驱动机制与影响。"""
    parsed = _parse_signals(signals)
    by_name = {s.name: s for s in parsed}
    anns = [a for a in (annotations or []) if isinstance(a, dict)]
    out: list[ResearchDriver] = []

    margin = by_name.get("margin_trend")
    quality = by_name.get("growth_quality")
    growth = by_name.get("growth_rate")
    valuation = by_name.get("valuation_level")
    risk_cov = by_name.get("risk_coverage")
    growth_drivers_sig = by_name.get("growth_drivers")

    if margin and margin.label == "deteriorating":
        has_comp = any(
            str(a.get("research_topic") or "") == "competition"
            or "competitive" in " ".join(str(x) for x in (a.get("supports") or []))
            for a in anns
        )
        if has_comp:
            out.append(
                _make(
                    signal=margin,
                    signal_name="margin_trend",
                    driver="pricing_pressure",
                    mechanism="竞争相关证据提示价格或份额承压，可能压制毛利率/净利率",
                    impact="利润率恢复存在不确定性，增长叙事需与盈利能力一并审视",
                    evidence_ids=_ev_ids_for_topics(
                        anns, {"competition", "competitive_pressure"}
                    ),
                    confidence=0.65,
                )
            )
        else:
            out.append(
                _make(
                    signal=margin,
                    signal_name="margin_trend",
                    driver="cost_increase",
                    mechanism="利润率走弱，在缺少明确竞争证据时，优先关注成本或产品结构变化",
                    impact="若成本压力持续，盈利质量难与收入扩张同步",
                    evidence_ids=list(margin.evidence_ids or [])[:4],
                    confidence=0.6,
                )
            )
            out.append(
                _make(
                    signal=margin,
                    signal_name="margin_trend",
                    driver="pricing_pressure",
                    mechanism="利润率走弱也可能来自售价承压或结构下沉，需进一步区分价格与成本",
                    impact="关键未知：走弱主因未证实前，对利润趋势判断应保持审慎",
                    evidence_ids=_ev_ids_for_topics(anns, {"competition", "risk"}),
                    confidence=0.5,
                )
            )

    if margin and margin.label == "improving":
        out.append(
            _make(
                signal=margin,
                signal_name="margin_trend",
                driver="margin_expansion",
                mechanism="利润率呈改善趋势，显示经营效率或产品结构可能优化",
                impact="若改善可延续，有助于支撑增长质量判断",
                evidence_ids=list(margin.evidence_ids or [])[:4],
                confidence=0.65,
            )
        )

    if quality and quality.label in {"medium", "low"}:
        tags = set(quality.drivers + quality.risks)
        if "margin_pressure" in tags or (margin and margin.label == "deteriorating"):
            out.append(
                _make(
                    signal=quality,
                    signal_name="growth_quality",
                    driver="volume_over_profit",
                    mechanism="收入扩张快于利润改善，增长更多由规模驱动而非盈利扩张",
                    impact="增长质量受利润率压力限制，需验证盈利能否跟上收入",
                    evidence_ids=list(quality.evidence_ids or [])[:4]
                    or _ev_ids_for_topics(anns, {"business_quality", "competition"}),
                    confidence=0.7,
                )
            )

    if growth and growth.label == "high" and (
        not quality or quality.label in {"high", "medium"}
    ):
        out.append(
            _make(
                signal=growth,
                signal_name="growth_rate",
                driver="demand_resilient",
                mechanism="可观测收入增速处于较高区间，反映需求或份额至少维持扩张态势",
                impact="增长水平为研究逻辑的重要支撑，但仍取决于盈利与风险覆盖",
                evidence_ids=list(growth.evidence_ids or [])[:4],
                confidence=float(growth.confidence or 0.6),
            )
        )

    if growth_drivers_sig and "revenue_expansion" in (
        growth_drivers_sig.drivers + [growth_drivers_sig.label]
    ):
        out.append(
            _make(
                signal=growth_drivers_sig,
                signal_name="growth_drivers",
                driver="revenue_expansion",
                mechanism="增长驱动信号指向收入扩张为主因",
                impact="需结合利润率与竞争环境判断扩张是否可持续",
                evidence_ids=list(growth_drivers_sig.evidence_ids or [])[:4],
                confidence=0.55,
            )
        )

    if valuation and valuation.label == "rich":
        out.append(
            _make(
                signal=valuation,
                signal_name="valuation_level",
                driver="multiple_compression_risk",
                mechanism="估值相对档位偏高，研究上需警惕倍数压缩对情景的影响",
                impact="乐观情景对经营改善的依赖更高（非买卖建议）",
                evidence_ids=list(valuation.evidence_ids or [])[:4],
                confidence=0.55,
            )
        )

    if risk_cov and risk_cov.label == "insufficient":
        out.append(
            _make(
                signal=risk_cov,
                signal_name="risk_coverage",
                driver="information_gap",
                mechanism="风险主题证据覆盖不足，关键风险变量尚未被充分观察",
                impact="研究逻辑存在盲区，结论置信度应下调",
                evidence_ids=_ev_ids_for_topics(anns, {"risk", "policy"})
                or list(risk_cov.evidence_ids or [])[:4],
                confidence=0.7,
            )
        )

    # 标注直接贡献的驱动（补充，避免与上重复同名过多）
    existing = {d.driver for d in out}
    for a in anns:
        if str(a.get("relevance") or "") not in {"high", "medium"}:
            continue
        for tag in a.get("supports") or []:
            tag_s = str(tag)
            if tag_s in existing:
                # 仅挂证据
                for d in out:
                    if d.driver == tag_s:
                        eid = str(a.get("evidence_id") or "")
                        if eid and eid not in d.evidence_ids:
                            d.evidence_ids.append(eid)
                continue
            if tag_s in {"risk_disclosure", "regulatory_action"}:
                out.append(
                    _make(
                        signal=risk_cov,
                        signal_name="risk_coverage",
                        driver=tag_s,
                        mechanism="定性证据提示风险披露或监管相关事项",
                        impact="需纳入研究逻辑的风险侧约束",
                        evidence_ids=[str(a.get("evidence_id") or "")]
                        if a.get("evidence_id")
                        else [],
                        confidence=0.55 if a.get("relevance") == "medium" else 0.65,
                    )
                )
                existing.add(tag_s)
            elif tag_s in {"competitive_pressure", "business_model"}:
                out.append(
                    _make(
                        signal=None,
                        signal_name=str(a.get("research_topic") or "qualitative"),
                        driver=tag_s,
                        mechanism=f"证据标注支持「{tag_s}」，可作为定性机制线索",
                        impact="应与财务信号交叉验证，避免孤立解读",
                        evidence_ids=[str(a.get("evidence_id") or "")]
                        if a.get("evidence_id")
                        else [],
                        confidence=0.55,
                    )
                )
                existing.add(tag_s)

    # 信号缺口也可形成 information_gap（若尚未有）
    lims = [str(x) for x in (signal_limitations or []) if x]
    if lims and "information_gap" not in existing:
        out.append(
            _make(
                signal=None,
                signal_name="signal_limitations",
                driver="information_gap",
                mechanism="部分分析信号因数据不足未能形成：" + "；".join(lims[:3]),
                impact="对应研究侧面仍属关键未知，需定向补证",
                confidence=0.5,
            )
        )

    # 去重：同 driver 保留置信更高者并合并证据
    by_driver: dict[str, ResearchDriver] = {}
    for d in out:
        prev = by_driver.get(d.driver)
        if prev is None or d.confidence >= prev.confidence:
            if prev is not None:
                d.evidence_ids = list(
                    dict.fromkeys(list(prev.evidence_ids) + list(d.evidence_ids))
                )[:6]
            by_driver[d.driver] = d
        else:
            prev.evidence_ids = list(
                dict.fromkeys(list(prev.evidence_ids) + list(d.evidence_ids))
            )[:6]
    return list(by_driver.values())


async def enrich_drivers_with_llm(
    *,
    model_router: Any,
    model_alias: str,
    drivers: list[ResearchDriver],
    evidence: list[dict[str, Any]] | None = None,
) -> list[ResearchDriver]:
    """对已有规则驱动轻量润色 mechanism/impact；失败原样返回。"""
    if model_router is None or not drivers:
        return drivers
    by_id = {
        str(e.get("id")): e
        for e in (evidence or [])
        if isinstance(e, dict) and e.get("id")
    }
    # 仅当至少一条关联长文证据时 enrich
    candidates: list[ResearchDriver] = []
    snippets: list[str] = []
    for d in drivers[:4]:
        texts = []
        for eid in d.evidence_ids[:2]:
            ev = by_id.get(str(eid)) or {}
            content = str(ev.get("content") or "")
            if len(content) >= _MIN_LLM_CHARS:
                texts.append(content[:400])
        if not texts and not d.mechanism:
            continue
        if texts:
            candidates.append(d)
            snippets.append(" | ".join(texts)[:600])
    if not candidates:
        return drivers

    prompt = (
        "为下列研究驱动润色 mechanism 与 impact（中文短句）。"
        "只输出 JSON 数组，每项 {driver, mechanism, impact}。"
        "禁止买卖建议、目标价、点预测或收益承诺。\n"
    )
    for d, snip in zip(candidates, snippets, strict=False):
        prompt += (
            f"\n[driver={d.driver}] signal={d.signal_name} "
            f"rule_mechanism={d.mechanism} evidence={snip}\n"
        )

    try:
        from agent_base.llm.types import ChatMessage, Role

        from financial_agent.llm.traced_router import reset_llm_node, set_llm_node

        token = set_llm_node("infer_research_drivers")
        try:
            result = await model_router.achat(
                model_alias,
                [ChatMessage(role=Role.USER, content=prompt)],
            )
        finally:
            reset_llm_node(token)
        text = ""
        if hasattr(result, "message") and result.message is not None:
            text = result.message.content or ""
        import json
        import re

        raw = text.strip()
        if raw.startswith("```"):
            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw)
        data = json.loads(raw)
        if not isinstance(data, list):
            return drivers
        by_drv = {d.driver: d for d in drivers}
        for row in data:
            if not isinstance(row, dict):
                continue
            key = str(row.get("driver") or "")
            if key not in by_drv:
                continue
            mech = _scrub(str(row.get("mechanism") or ""))
            imp = _scrub(str(row.get("impact") or ""))
            if mech:
                by_drv[key].mechanism = mech
            if imp:
                by_drv[key].impact = imp
            by_drv[key].method = "rule_v1+llm"
        return list(by_drv.values())
    except Exception:  # noqa: BLE001
        return drivers


__all__ = ["build_research_drivers", "enrich_drivers_with_llm"]
