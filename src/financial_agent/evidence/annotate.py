"""Evidence 研究标注：规则必做，长文定性可选 LLM 标签。"""

from __future__ import annotations

from typing import Any

from financial_agent.research.procedure.topic_coverage import TOPIC_KEYS

_MIN_LLM_CHARS = 120
_QUAL_PROVIDERS = frozenset({"tavily", "cninfo", "disclosure", "akshare"})

_DOMAIN_FOR_TOPIC = {
    "risk": "risk",
    "policy": "risk",
    "industry_change": "risk",
    "competition": "competition",
    "business_quality": "business",
    "industry": "business",
    "disclosure": "risk",
}


def annotate_evidence_rules(
    evidence: list[dict[str, Any]] | list[Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """规则标注：写入 research_topic/domain/relevance/supports/stance。

    返回 (更新后的 evidence dict 列表, annotations 列表)。
    """
    updated: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    for raw in evidence or []:
        if hasattr(raw, "model_dump"):
            item = raw.model_dump()
        elif isinstance(raw, dict):
            item = dict(raw)
        else:
            continue
        meta = dict(item.get("metadata") or {})
        content = str(item.get("content") or "")
        provider = str(meta.get("provider") or "").lower()
        existing_topic = str(meta.get("topic") or meta.get("research_topic") or "").lower()

        matched_topic = existing_topic if existing_topic in TOPIC_KEYS else ""
        if not matched_topic:
            for topic, keys in TOPIC_KEYS.items():
                if any(k in content for k in keys):
                    matched_topic = topic
                    break
        if not matched_topic and provider == "tavily":
            matched_topic = "risk"

        relevance = "low"
        if matched_topic:
            keys = TOPIC_KEYS.get(matched_topic, ())
            hits = sum(1 for k in keys if k in content)
            if len(content) >= 80 and hits >= 2:
                relevance = "high"
            elif len(content) >= 40 and hits >= 1:
                relevance = "medium"
            elif hits >= 1 or existing_topic:
                relevance = "medium"

        supports: list[str] = []
        if matched_topic == "risk":
            supports.append("risk_disclosure")
            if any(k in content for k in ("处罚", "违规", "诉讼")):
                supports.append("regulatory_action")
        elif matched_topic == "competition":
            supports.append("competitive_pressure")
        elif matched_topic == "business_quality":
            supports.append("business_model")

        stance = "neutral"
        if any(k in content for k in ("下降", "承压", "风险", "不及预期", "下滑")):
            stance = "contradicts"
        elif any(k in content for k in ("增长", "提升", "扩张", "领先")):
            stance = "supports"

        if matched_topic:
            meta["research_topic"] = matched_topic
            meta["domain"] = _DOMAIN_FOR_TOPIC.get(matched_topic, "general")
            meta["relevance"] = relevance
            meta["supports"] = supports
            meta["stance"] = stance
            meta["annotate_method"] = "rule_v1"
            if not meta.get("topic"):
                meta["topic"] = matched_topic

        item["metadata"] = meta
        updated.append(item)
        if matched_topic:
            annotations.append(
                {
                    "evidence_id": item.get("id"),
                    "research_topic": matched_topic,
                    "domain": meta.get("domain"),
                    "relevance": relevance,
                    "supports": supports,
                    "stance": stance,
                    "annotate_method": "rule_v1",
                }
            )
    return updated, annotations


async def enrich_annotations_with_llm(
    *,
    model_router: Any,
    model_alias: str,
    evidence: list[dict[str, Any]],
    annotations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """对长文定性证据补充 supports 标签；失败则原样返回。禁止买卖结论。"""
    if model_router is None:
        return annotations
    candidates = []
    by_id = {str(e.get("id")): e for e in evidence if e.get("id")}
    for ann in annotations:
        eid = str(ann.get("evidence_id") or "")
        ev = by_id.get(eid) or {}
        meta = ev.get("metadata") or {}
        provider = str(meta.get("provider") or "").lower()
        content = str(ev.get("content") or "")
        if len(content) < _MIN_LLM_CHARS:
            continue
        if provider and provider not in _QUAL_PROVIDERS and "tavily" not in provider:
            # 允许空 provider 的披露正文
            if provider:
                continue
        candidates.append((ann, content[:800]))
    if not candidates:
        return annotations

    # 轻量：一次最多 4 条，避免烧预算
    batch = candidates[:4]
    prompt = (
        "为下列证据片段提取研究标签 supports（短英文蛇形标签，最多4个）。"
        "只输出 JSON 数组，每项 {evidence_id, supports:[...]}。"
        "禁止买卖建议、目标价或投资结论。\n"
    )
    for ann, content in batch:
        prompt += f"\n[{ann.get('evidence_id')}] {content}\n"

    try:
        from agent_base.llm.types import ChatMessage, Role

        from financial_agent.llm.traced_router import reset_llm_node, set_llm_node

        token = set_llm_node("annotate_evidence")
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
            return annotations
        by_ann = {str(a.get("evidence_id")): a for a in annotations}
        for row in data:
            if not isinstance(row, dict):
                continue
            eid = str(row.get("evidence_id") or "")
            supports = [str(x) for x in (row.get("supports") or []) if x][:4]
            if eid in by_ann and supports:
                merged = list(dict.fromkeys(list(by_ann[eid].get("supports") or []) + supports))
                by_ann[eid]["supports"] = merged
                by_ann[eid]["annotate_method"] = "rule_v1+llm"
        # 同步回 evidence metadata
        for ev in evidence:
            eid = str(ev.get("id") or "")
            if eid in by_ann:
                meta = dict(ev.get("metadata") or {})
                meta["supports"] = list(by_ann[eid].get("supports") or [])
                meta["annotate_method"] = by_ann[eid].get("annotate_method")
                ev["metadata"] = meta
        return list(by_ann.values())
    except Exception:  # noqa: BLE001
        return annotations


__all__ = ["annotate_evidence_rules", "enrich_annotations_with_llm"]
