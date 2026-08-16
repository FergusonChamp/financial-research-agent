"""可审计的同业集合：静态兜底 + 可注入动态发现。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol


# ticker → 同行代码列表（明确可审计，非黑盒）
PEER_UNIVERSE: dict[str, list[tuple[str, str]]] = {
    "600519": [("000858", "五粮液"), ("000568", "泸州老窖"), ("600809", "山西汾酒")],
    "300750": [("002594", "比亚迪"), ("300014", "亿纬锂能"), ("002460", "赣锋锂业")],
    "600036": [("601398", "工商银行"), ("601288", "农业银行"), ("601166", "兴业银行")],
    "002594": [("300750", "宁德时代"), ("601633", "长城汽车"), ("600104", "上汽集团")],
    "601318": [("601601", "中国太保"), ("601336", "新华保险"), ("601628", "中国人寿")],
    "688981": [("603986", "兆易创新"), ("002371", "北方华创"), ("688012", "中微公司")],
    "600276": [("000963", "华东医药"), ("600196", "复星医药"), ("002422", "科伦药业")],
    "000333": [("000651", "格力电器"), ("600690", "海尔智家"), ("002032", "苏泊尔")],
    "000858": [("600519", "贵州茅台"), ("000568", "泸州老窖"), ("600809", "山西汾酒")],
}


@dataclass(frozen=True)
class PeerCandidate:
    ticker: str
    name: str
    source: str = "static"  # static | industry_api | injected
    reason: str = ""
    metadata: dict = field(default_factory=dict)


class PeerDiscovery(Protocol):
    def discover(
        self, ticker: str, *, industry: str | None = None, limit: int = 5
    ) -> list[PeerCandidate]:
        ...


PeerDiscoveryFn = Callable[..., list[PeerCandidate]]


def _normalize_code(ticker: str) -> str:
    return str(ticker or "").zfill(6)


def static_peers_for(ticker: str) -> list[PeerCandidate]:
    code = _normalize_code(ticker)
    return [
        PeerCandidate(
            ticker=peer_code,
            name=peer_name,
            source="static",
            reason="PEER_UNIVERSE",
        )
        for peer_code, peer_name in PEER_UNIVERSE.get(code, [])
    ]


def peers_for(ticker: str, industry: str | None = None) -> list[tuple[str, str]]:
    """兼容旧接口：仅返回 (ticker, name)。"""
    _ = industry
    return [(p.ticker, p.name) for p in static_peers_for(ticker)]


def discover_peers(
    ticker: str,
    *,
    industry: str | None = None,
    limit: int = 5,
    discovery: PeerDiscovery | PeerDiscoveryFn | None = None,
) -> list[PeerCandidate]:
    """静态兜底 + 可选动态发现；动态结果可审计且可在测试中注入。"""
    code = _normalize_code(ticker)
    seen: set[str] = set()
    out: list[PeerCandidate] = []

    def _add(items: list[PeerCandidate]) -> None:
        for item in items:
            peer_code = _normalize_code(item.ticker)
            if not peer_code or peer_code == code or peer_code in seen:
                continue
            seen.add(peer_code)
            out.append(
                PeerCandidate(
                    ticker=peer_code,
                    name=item.name or peer_code,
                    source=item.source,
                    reason=item.reason,
                    metadata=dict(item.metadata or {}),
                )
            )
            if len(out) >= limit:
                return

    _add(static_peers_for(code))
    if discovery is not None and len(out) < limit:
        if hasattr(discovery, "discover"):
            dynamic = discovery.discover(code, industry=industry, limit=limit)  # type: ignore[union-attr]
        else:
            dynamic = discovery(code, industry=industry, limit=limit)  # type: ignore[operator]
        _add(list(dynamic or []))

    if not out and industry:
        # 明确缺口：无静态、无动态结果时返回空，由上层记 missing_peer
        return []
    return out[:limit]
