"""研究能力注册表。"""

from __future__ import annotations

from financial_agent.research.capabilities.schema import ResearchCapability


class CapabilityRegistry:
    """按 id 注册/查询 ResearchCapability。"""

    def __init__(self) -> None:
        self._by_id: dict[str, ResearchCapability] = {}

    def register(self, capability: ResearchCapability) -> None:
        self._by_id[capability.id] = capability

    def get(self, capability_id: str) -> ResearchCapability | None:
        return self._by_id.get(capability_id)

    def list(self) -> list[ResearchCapability]:
        return list(self._by_id.values())

    def ids(self) -> set[str]:
        return set(self._by_id)

    def find_for_metric(
        self,
        metric: str,
        *,
        requirement_type: str | None = None,
        prefer_peer: bool = False,
    ) -> ResearchCapability | None:
        candidates = [
            cap
            for cap in self._by_id.values()
            if metric in cap.supported_metrics
            and (
                not requirement_type
                or requirement_type in cap.requirement_types
                or not cap.requirement_types
            )
        ]
        if not candidates:
            return None
        if prefer_peer:
            peer = next(
                (c for c in candidates if "peer_metric" in c.requirement_types),
                None,
            )
            if peer is not None:
                return peer
        # 优先更具体的 requirement_type 匹配
        if requirement_type:
            typed = [c for c in candidates if requirement_type in c.requirement_types]
            if typed:
                candidates = typed
        return max(candidates, key=lambda c: c.confidence)

    def find_for_topic(self, topic: str) -> ResearchCapability | None:
        candidates = [
            cap for cap in self._by_id.values() if topic in cap.supported_topics
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda c: c.confidence)


_DEFAULT_REGISTRY: CapabilityRegistry | None = None


def get_default_registry() -> CapabilityRegistry:
    global _DEFAULT_REGISTRY
    if _DEFAULT_REGISTRY is None:
        from financial_agent.research.capabilities.catalog import build_default_registry

        _DEFAULT_REGISTRY = build_default_registry()
    return _DEFAULT_REGISTRY


def reset_default_registry_for_tests() -> None:
    global _DEFAULT_REGISTRY
    _DEFAULT_REGISTRY = None


__all__ = [
    "CapabilityRegistry",
    "get_default_registry",
    "reset_default_registry_for_tests",
]
