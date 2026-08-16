"""轻量研究 Memory：STM 当前任务上下文 + LTM 简单偏好。"""

from __future__ import annotations

from dataclasses import dataclass, field

from financial_agent.evidence.schemas import MemorySummary

_PREF_TO_METRICS: dict[str, list[str]] = {
    "关注现金流": ["cash_flow"],
    "关注估值": ["pe", "pb"],
    "关注成长性": ["revenue_growth", "cagr"],
    "关注盈利能力": ["margin"],
    "关注风险因素": ["margin"],
}


@dataclass
class ResearchMemoryStore:
    """进程内 Memory，不依赖 Redis。"""

    current_entity: str | None = None
    current_period: str | None = None
    recent_task_ids: list[str] = field(default_factory=list)
    preferences: list[str] = field(default_factory=list)
    preferred_metrics: list[str] = field(default_factory=list)
    last_plan_summary: str | None = None

    def load_summary(self) -> MemorySummary:
        return MemorySummary(
            current_entity=self.current_entity,
            current_period=self.current_period,
            recent_task_ids=list(self.recent_task_ids[-8:]),
            preferences=list(self.preferences),
            preferred_metrics=list(self.preferred_metrics),
        )

    @classmethod
    def from_summary(cls, summary: dict | MemorySummary | None) -> "ResearchMemoryStore":
        if summary is None:
            return cls()
        if isinstance(summary, MemorySummary):
            data = summary.model_dump()
        else:
            data = dict(summary or {})
        return cls(
            current_entity=data.get("current_entity"),
            current_period=data.get("current_period"),
            recent_task_ids=list(data.get("recent_task_ids") or []),
            preferences=list(data.get("preferences") or []),
            preferred_metrics=list(data.get("preferred_metrics") or []),
        )

    def save_research_context(
        self,
        *,
        entity: str | None,
        period: str | None,
        task_ids: list[str] | None = None,
        plan_summary: str | None = None,
    ) -> None:
        if entity:
            self.current_entity = entity
        if period:
            self.current_period = period
        if task_ids:
            self.recent_task_ids = list(task_ids)[-8:]
        if plan_summary:
            self.last_plan_summary = plan_summary

    def add_preference(self, preference: str) -> None:
        pref = preference.strip()
        if pref and pref not in self.preferences:
            self.preferences.append(pref)
        for metric in _PREF_TO_METRICS.get(pref, []):
            if metric not in self.preferred_metrics:
                self.preferred_metrics.append(metric)

    def infer_preferences_from_query(self, query: str) -> None:
        """极简偏好提取，不做复杂 memory extraction。"""
        mapping = {
            "现金流": "关注现金流",
            "估值": "关注估值",
            "成长": "关注成长性",
            "利润": "关注盈利能力",
            "风险": "关注风险因素",
            "margin": "关注盈利能力",
            "PE": "关注估值",
            "PB": "关注估值",
        }
        for key, pref in mapping.items():
            if key in query:
                self.add_preference(pref)
