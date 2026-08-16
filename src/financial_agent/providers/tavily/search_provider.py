"""Tavily 搜索 → Evidence（定性/风险兜底）。"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

import httpx

from financial_agent.evidence.schemas import Evidence
from financial_agent.providers.keys import resolve_tavily_api_key

_TOPIC_HINTS: dict[str, str] = {
    "risk": "风险提示 经营风险 政策风险 监管处罚",
    "policy": "政策风险 监管变化 行业政策",
    "industry_change": "行业变化 产业政策 周期风险",
    "competition": "竞争格局 市场份额 同行对比",
    "business_quality": "商业模式 护城河 业务概览",
    "disclosure": "公告 重大事项",
}

_TOPIC_ALIAS: dict[str, str] = {
    "policy": "risk",
    "industry_change": "risk",
    "industry": "business_quality",
}


class TavilySearchProvider:
    SOURCE = "tavily://search"

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = resolve_tavily_api_key(api_key)

    def build_query(
        self,
        *,
        company: str,
        ticker: str,
        topic: str = "risk",
        extra: str = "",
    ) -> str:
        raw = str(topic or "risk").strip().lower()
        hint = _TOPIC_HINTS.get(raw) or _TOPIC_HINTS.get(
            _TOPIC_ALIAS.get(raw, raw), "风险提示 经营风险"
        )
        parts = [company or "", ticker or "", hint, extra or ""]
        return " ".join(p for p in parts if p).strip()

    def search_to_evidence(
        self,
        query: str,
        *,
        company: str = "",
        ticker: str = "",
        topic: str = "risk",
        max_results: int = 5,
    ) -> tuple[list[Evidence], list[str]]:
        """调用 Tavily REST；无 Key / 失败时返回空列表 + warnings。"""
        warnings: list[str] = []
        if not self.api_key:
            warnings.append("tavily_skip:missing_api_key")
            return [], warnings
        q = (query or "").strip() or self.build_query(
            company=company, ticker=ticker, topic=topic
        )
        if not q:
            warnings.append("tavily_skip:empty_query")
            return [], warnings

        payload = {
            "api_key": self.api_key,
            "query": q,
            "search_depth": "basic",
            "include_answer": False,
            "max_results": max(1, min(int(max_results), 8)),
        }
        try:
            with httpx.Client(timeout=30.0) as client:
                resp = client.post("https://api.tavily.com/search", json=payload)
                resp.raise_for_status()
                data = resp.json()
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"tavily_search_failed:{exc}")
            return [], warnings

        results = list(data.get("results") or [])
        if not results:
            warnings.append("tavily_search_empty")
            return [], warnings

        fetched = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        evidence: list[Evidence] = []
        for item in results[: max_results]:
            if not isinstance(item, dict):
                continue
            title = str(item.get("title") or "").strip()
            content = str(item.get("content") or item.get("snippet") or "").strip()
            url = str(item.get("url") or "").strip()
            if not title and not content:
                continue
            body = "；".join(p for p in (title, content, f"来源：{url}" if url else "") if p)
            score = item.get("score")
            try:
                score_f = float(score) if score is not None else 0.55
            except (TypeError, ValueError):
                score_f = 0.55
            evidence.append(
                Evidence(
                    id=f"tavily_{ticker or 'q'}_{uuid4().hex[:8]}",
                    source=self.SOURCE,
                    document=title or f"{company} {topic} 检索",
                    date=None,
                    period=None,
                    content=body,
                    metadata={
                        "company": company,
                        "ticker": ticker,
                        "document_type": "research",
                        "provider": "tavily",
                        "topic": topic,
                        "url": url,
                        "fetched_at": fetched,
                        "query": q,
                    },
                    score=min(max(score_f, 0.1), 0.9),
                )
            )
        if not evidence:
            warnings.append("tavily_no_usable_results")
        return evidence, warnings


__all__ = ["TavilySearchProvider"]
