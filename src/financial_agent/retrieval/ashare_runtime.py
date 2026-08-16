"""运行时 A 股检索：真实 Provider 生成文档 + 可选 BM25 排序。"""

from __future__ import annotations

import re
from typing import Any

from financial_agent.evidence.schemas import Evidence
from financial_agent.providers.ashare.cache import FileCache
from financial_agent.providers.ashare.competition import build_competition_evidence
from financial_agent.providers.ashare.disclosure_provider import AshareDisclosureProvider
from financial_agent.providers.ashare.errors import (
    DisclosureEmptyError,
    ProviderUnavailableError,
)
from financial_agent.providers.ashare.financial_provider import AshareFinancialProvider
from financial_agent.providers.ashare.peers import discover_peers
from financial_agent.retrieval.financial_retriever import FinancialRetriever, expand_text_for_bm25

_COMPETITION_KEYS = ("竞争", "格局", "市占", "同行", "对手", "行业", "competition", "peer")
_GROWTH_KEYS = ("增长", "营收", "收入", "cagr", "yoy", "growth")
_PROFIT_KEYS = ("盈利", "利润率", "毛利率", "净利率", "roe", "roa", "profit")


class AshareRuntimeBackend:
    """按公司动态拉取真实 Evidence，再按 query 内排序。"""

    def __init__(
        self,
        *,
        financial: AshareFinancialProvider | None = None,
        disclosure: AshareDisclosureProvider | None = None,
        cache: FileCache | None = None,
    ) -> None:
        cache = cache or FileCache()
        self.financial = financial or AshareFinancialProvider(cache=cache)
        self.disclosure = disclosure or AshareDisclosureProvider(cache=cache)

    def _years_from_filters(self, filters: dict[str, Any] | None) -> tuple[int, int]:
        filters = filters or {}
        period = str(filters.get("period") or "")
        m = re.search(r"(20\d{2}).*?(20\d{2})", period)
        if m:
            return int(m.group(1)), int(m.group(2))
        start = filters.get("start_year")
        end = filters.get("end_year")
        if start and end:
            return int(start), int(end)
        return 2021, 2024

    def _is_competition_query(
        self, queries: list[str], filters: dict[str, Any]
    ) -> bool:
        topic = str(filters.get("topic") or "").lower()
        if topic in {"competition", "industry", "peers"}:
            return True
        text = " ".join(queries).lower()
        return any(k.lower() in text for k in _COMPETITION_KEYS)

    def _topic_flags(
        self, queries: list[str], filters: dict[str, Any]
    ) -> dict[str, bool]:
        topic = str(filters.get("topic") or "").lower()
        text = " ".join(queries).lower()
        want_competition = self._is_competition_query(queries, filters)
        want_growth = topic in {"growth", "financials"} or any(
            k in text for k in _GROWTH_KEYS
        )
        want_profit = topic in {"profitability", "peer_compare"} or any(
            k in text for k in _PROFIT_KEYS
        )
        want_valuation = topic == "valuation" or any(
            k in text for k in ("估值", "pe", "pb", "市盈")
        )
        # policy/industry_change 归一为风险披露检索
        qual_topics = {
            "risk",
            "policy",
            "industry_change",
            "business_quality",
            "disclosure",
            "competition",
        }
        return {
            "competition": want_competition,
            "growth": want_growth,
            "profitability": want_profit,
            "valuation": want_valuation,
            "disclosure": want_competition
            or topic in qual_topics
            or any(k in text for k in ("风险", "业务", "披露", "公告", "处罚", "监管", "竞争")),
        }

    def _peer_financial_rows(
        self,
        ticker: str,
        *,
        industry: str | None = None,
        start_year: int = 2022,
        end_year: int = 2024,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        peers = discover_peers(ticker, industry=industry, limit=limit)
        for peer in peers:
            try:
                abstracts = self.financial.annual_financial_evidence(
                    ticker=peer.ticker,
                    company=peer.name,
                    start_year=start_year,
                    end_year=end_year,
                )
            except Exception:  # noqa: BLE001
                rows.append(
                    {
                        "ticker": peer.ticker,
                        "name": peer.name,
                        "degradation": ["peer_provider_failed"],
                        "source": peer.source,
                    }
                )
                continue
            if not abstracts:
                rows.append(
                    {
                        "ticker": peer.ticker,
                        "name": peer.name,
                        "degradation": ["peer_evidence_empty"],
                        "source": peer.source,
                    }
                )
                continue
            latest = abstracts[-1]
            meta = latest.metadata or {}
            rows.append(
                {
                    "ticker": peer.ticker,
                    "name": peer.name,
                    "period": latest.period,
                    "revenue": meta.get("revenue"),
                    "net_profit": meta.get("net_profit"),
                    "gross_margin": meta.get("gross_margin"),
                    "roe": meta.get("roe"),
                    "evidence_id": latest.id,
                    "source": peer.source,
                }
            )
        return rows

    async def retrieve(
        self,
        queries: list[str],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[Any]:
        filters = filters or {}
        company = str(filters.get("company") or "").strip()
        ticker = str(filters.get("ticker") or "").strip()
        if not ticker:
            return []
        start_year, end_year = self._years_from_filters(filters)
        flags = self._topic_flags(queries, filters)
        want_competition = flags["competition"]
        evidence: list[Evidence] = []
        pack_errors: list[str] = []
        try:
            evidence.extend(
                self.financial.build_evidence_pack(
                    ticker=ticker,
                    company=company or ticker,
                    start_year=start_year,
                    end_year=end_year,
                )
            )
        except ProviderUnavailableError as exc:
            pack_errors.append(f"financial_provider:{exc}")

        if want_competition:
            try:
                evidence.extend(
                    build_competition_evidence(
                        ticker=ticker,
                        company=company or ticker,
                        industry=str(filters.get("industry") or "") or None,
                        peer_rows=self._peer_financial_rows(
                            ticker,
                            industry=str(filters.get("industry") or "") or None,
                            start_year=max(start_year, 2022),
                            end_year=end_year,
                            limit=int(filters.get("peer_limit") or 5),
                        ),
                    )
                )
            except Exception as exc:  # noqa: BLE001
                pack_errors.append(f"competition:{exc}")

        # 增长/盈利默认仍保留披露补充；纯估值可少拉披露
        want_disclosure = flags["disclosure"] or flags["growth"] or flags["profitability"]
        disclosure_before = len(evidence)
        if want_disclosure or not flags["valuation"] or want_competition:
            try:
                evidence.extend(
                    self.disclosure.to_evidence(
                        ticker=ticker,
                        company=company or ticker,
                        start_date=f"{start_year}0101",
                        end_date=f"{end_year}1231",
                        max_docs=6 if want_competition else 4,
                    )
                )
            except (DisclosureEmptyError, ProviderUnavailableError) as exc:
                pack_errors.append(f"disclosure:{exc}")

        # 定性/风险：巨潮为空或仅标题/无实质正文时 Tavily 兜底
        disclosure_slice = evidence[disclosure_before:]
        filter_topic = str(filters.get("topic") or "").lower()
        # 检索主题归一：policy/industry_change → risk
        _topic_alias = {
            "policy": "risk",
            "industry_change": "risk",
            "industry": "business_quality",
        }
        resolved_topic = _topic_alias.get(filter_topic, filter_topic)
        need_qual = bool(
            want_disclosure
            or want_competition
            or flags.get("disclosure")
            or resolved_topic
            in {"risk", "business_quality", "disclosure", "competition"}
        )
        topic = "competition" if want_competition and not resolved_topic else "risk"
        if resolved_topic in {"business_quality", "disclosure", "risk", "competition"}:
            topic = resolved_topic
        if need_qual and _needs_tavily_qual_fallback(disclosure_slice, topic=topic):
            try:
                from financial_agent.providers.tavily.search_provider import (
                    TavilySearchProvider,
                )

                tav = TavilySearchProvider()
                tav_ev, tav_warn = tav.search_to_evidence(
                    tav.build_query(
                        company=company or ticker,
                        ticker=ticker,
                        topic=topic,
                        extra=" ".join(queries)[:80],
                    ),
                    company=company or ticker,
                    ticker=ticker,
                    topic=topic,
                    max_results=5,
                )
                if tav_warn:
                    pack_errors.extend(tav_warn)
                evidence.extend(tav_ev)
            except Exception as exc:  # noqa: BLE001
                pack_errors.append(f"tavily:{exc}")

        # metadata filter：document_type / topic / ticker
        evidence = _apply_metadata_filters(evidence, filters)
        if pack_errors and evidence:
            # 不静默：把退化信息挂到首条结构化证据 metadata
            first = evidence[0]
            meta = dict(first.metadata or {})
            meta["pack_degradation"] = pack_errors
            evidence[0] = first.model_copy(update={"metadata": meta})

        query_text = " ".join(queries)
        ranked = _rank_evidence(evidence, query_text, prefer_competition=want_competition)
        # 结构化财务摘要始终优先，避免巨潮标题条目挤掉可计 Evidence
        structured = [
            ev
            for ev in ranked
            if str((ev.metadata or {}).get("provider") or "")
            in {"akshare", "tushare", "peer_universe"}
            or str(ev.source or "").startswith("akshare://")
            or str(ev.source or "").startswith("ashare://")
            or str(ev.source or "").startswith("tushare://")
        ]
        others = [ev for ev in ranked if ev not in structured]
        if want_competition:
            # 竞争查询时竞争材料优先于普通年报页
            competition = [
                ev
                for ev in structured
                if (ev.metadata or {}).get("topic") == "competition"
            ]
            rest_struct = [ev for ev in structured if ev not in competition]
            ranked = competition + rest_struct + others
        else:
            ranked = structured + others

        # 强制保留估值相关 Evidence，避免 top_k 裁掉 market snapshot
        pinned = [ev for ev in ranked if _is_pinned_valuation_evidence(ev)]
        # 定性 topic：钉住已标注主题 / Tavily 证据，避免被财务摘要挤出 top_k
        if resolved_topic in {
            "risk",
            "competition",
            "business_quality",
            "disclosure",
        }:
            for ev in ranked:
                if ev in pinned:
                    continue
                meta = ev.metadata or {}
                if str(meta.get("topic") or "") == resolved_topic or str(
                    meta.get("provider") or ""
                ) in {"tavily", "peer_universe"}:
                    pinned.append(ev)
        pinned_ids = {id(ev) for ev in pinned}
        rest = [ev for ev in ranked if id(ev) not in pinned_ids]
        budget = max(top_k * 2, top_k)
        keep_rest = max(0, budget - len(pinned))
        selected = pinned + rest[:keep_rest]

        # 转为 InMemoryHit-like dict for FinancialRetriever.hit_to_evidence
        hits = []
        for ev in selected:
            hits.append(
                {
                    "chunk_id": ev.id,
                    "score": ev.score or 0.5,
                    "content": ev.content,
                    "metadata": {
                        **(ev.metadata or {}),
                        "source": ev.source,
                        "document": ev.document,
                        "page": ev.page,
                        "date": ev.date,
                        "period": ev.period,
                        "original_content": ev.content,
                        "company": (ev.metadata or {}).get("company") or company,
                        "document_type": (ev.metadata or {}).get("document_type"),
                        "topic": (ev.metadata or {}).get("topic"),
                    },
                }
            )
        return hits


def _is_pinned_valuation_evidence(ev: Evidence) -> bool:
    """含股价/PE/PB 的市场快照不得被 top_k 裁掉。"""
    meta = ev.metadata or {}
    if meta.get("price") is not None:
        return True
    doc_type = str(meta.get("document_type") or "")
    if doc_type == "announcement" and (
        meta.get("pe") is not None or meta.get("pb") is not None
    ):
        return True
    return False


_QUAL_TOPIC_KEYS: dict[str, tuple[str, ...]] = {
    "risk": ("风险", "处罚", "监管", "诉讼", "合规", "警示", "违规"),
    "competition": ("竞争", "市占", "格局", "同行", "对手", "份额"),
    "business_quality": ("商业模式", "护城河", "业务", "品牌", "渠道"),
    "disclosure": ("公告", "披露", "重大事项"),
}


def _needs_tavily_qual_fallback(
    disclosure_evidence: list[Evidence], *, topic: str
) -> bool:
    """巨潮无结果，或仅有标题/年报目录而无定性关键词正文时需要 Tavily。"""
    if not disclosure_evidence:
        return True
    keys = _QUAL_TOPIC_KEYS.get(topic) or _QUAL_TOPIC_KEYS["risk"]
    for ev in disclosure_evidence:
        meta = ev.metadata or {}
        if str(meta.get("provider") or "") == "tavily":
            return False
        content = str(ev.content or "").strip()
        if len(content) < 80:
            continue
        if any(k in content for k in keys):
            return False
    return True


def _document_type_match(meta_type: Any, doc_type: Any) -> bool:
    """document_type 过滤：支持 filters 中为 list/tuple 的常见形态。"""
    if not doc_type:
        return True
    if isinstance(doc_type, (list, tuple, set, frozenset)):
        return meta_type in set(doc_type)
    return meta_type == doc_type


def _apply_metadata_filters(
    evidence: list[Evidence], filters: dict[str, Any]
) -> list[Evidence]:
    doc_type = filters.get("document_type")
    topic = filters.get("topic")
    if not doc_type and not topic:
        return evidence
    qual_topics = {"risk", "competition", "business_quality", "policy", "disclosure"}
    out: list[Evidence] = []
    for ev in evidence:
        meta = ev.metadata or {}
        meta_doc = meta.get("document_type")
        provider = str(meta.get("provider") or "")
        meta_topic = str(meta.get("topic") or "")
        if doc_type and not _document_type_match(meta_doc, doc_type):
            # 定性 research 证据（Tavily / 竞争包）在 topic 匹配时放行
            allow_research = meta_doc == "research" and (
                topic in qual_topics
                or meta_topic in qual_topics
                or provider in {"tavily", "peer_universe"}
            )
            if not allow_research:
                continue
        if topic and topic == "competition":
            # 保留竞争材料 + 财务摘要（规模对照仍需要）
            if meta.get("topic") != "competition" and meta.get("provider") not in {
                "akshare",
                "peer_universe",
                "tavily",
            }:
                # 仍保留带页码的年报页，供定位
                if meta.get("provider") != "cninfo":
                    continue
        out.append(ev)
    return out or evidence


def _rank_evidence(
    evidence: list[Evidence],
    query: str,
    *,
    prefer_competition: bool = False,
) -> list[Evidence]:
    if not evidence:
        return []
    q = expand_text_for_bm25(query).lower()
    tokens = [t for t in re.split(r"\s+", q) if t]

    def score(ev: Evidence) -> float:
        text = expand_text_for_bm25(f"{ev.document} {ev.content}").lower()
        base = float(ev.score or 0.5)
        hit = sum(1 for t in tokens if t in text)
        # 偏好财务摘要
        doc_type = (ev.metadata or {}).get("document_type")
        bonus = 0.2 if doc_type == "annual_report" else 0.0
        if "市场" in (ev.document or "") or (ev.metadata or {}).get("price") is not None:
            bonus += 0.1
        if prefer_competition and (ev.metadata or {}).get("topic") == "competition":
            bonus += 0.35
        if prefer_competition and any(k in text for k in ("竞争", "同行", "格局", "市占")):
            bonus += 0.15
        if ev.page is not None:
            bonus += 0.05
        return base + 0.05 * hit + bonus

    return sorted(evidence, key=score, reverse=True)


def build_ashare_runtime_retriever(
    *,
    cache: FileCache | None = None,
) -> FinancialRetriever:
    backend = AshareRuntimeBackend(cache=cache)
    return FinancialRetriever(
        backend=backend,
        backend_kind="ashare_runtime",
        strategy_name="provider+rank",
    )
