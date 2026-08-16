"""定性主题 Evidence 实质覆盖检查。"""

from __future__ import annotations

from typing import Any

TOPIC_KEYS: dict[str, tuple[str, ...]] = {
    "risk": ("风险", "处罚", "监管", "诉讼", "合规", "警示", "违规", "不利"),
    "competition": ("竞争", "市占", "格局", "同行", "对手", "份额"),
    "business_quality": ("商业模式", "护城河", "业务", "品牌", "渠道"),
    "policy": ("政策", "监管", "法规"),
    "industry_change": ("行业", "产业", "周期"),
    "industry": ("行业", "产业"),
}

_MIN_CONTENT_LEN = 80


def topics_for_step(
    *,
    step_id: str,
    input_requirements: list[str] | None = None,
    capability_id: str | None = None,
) -> list[str]:
    """推断步骤应覆盖的主题。"""
    topics: list[str] = []
    sid = str(step_id or "").lower()
    if "risk" in sid:
        topics.append("risk")
    if "competition" in sid:
        topics.append("competition")
    if "business" in sid or "overview" in sid:
        topics.append("business_quality")
    for key in input_requirements or []:
        k = str(key).lower()
        if k in TOPIC_KEYS and k not in topics:
            topics.append(k)
    if not topics and str(capability_id or "") == "qualitative_topic_research":
        topics.append("risk")
    return topics


def evidence_covers_topics(
    evidence: list[Any],
    topics: list[str],
    *,
    min_len: int = _MIN_CONTENT_LEN,
) -> bool:
    """至少一条证据内容足够长且命中任一主题关键词。"""
    if not topics:
        return bool(evidence)
    keys: list[str] = []
    for t in topics:
        keys.extend(TOPIC_KEYS.get(t, (t,)))
    if not keys:
        return bool(evidence)
    qual_providers = {"tavily", "peer_universe", "cninfo", "disclosure"}
    for item in evidence or []:
        if isinstance(item, dict):
            content = str(item.get("content") or "")
            meta = item.get("metadata") or {}
            topic = str(meta.get("topic") or meta.get("research_topic") or "")
        else:
            content = str(getattr(item, "content", None) or "")
            meta = getattr(item, "metadata", None) or {}
            topic = str((meta or {}).get("topic") or (meta or {}).get("research_topic") or "")
        provider = str((meta or {}).get("provider") or "")
        blob = f"{content} {topic}"
        # 已标注定性 provider 且 topic 对齐时，放宽最短正文门槛
        tagged = (
            topic in topics
            and provider in qual_providers
            and len(content.strip()) >= max(40, min_len // 2)
        )
        if tagged:
            return True
        if len(content.strip()) < min_len:
            continue
        if any(k in blob for k in keys):
            return True
    return False


__all__ = ["TOPIC_KEYS", "evidence_covers_topics", "topics_for_step"]
