"""按 focus_areas + requirements 动态组合 ResearchStep（非题型穷举）。"""

from __future__ import annotations

from typing import Any

from financial_agent.research.procedure.schema import ResearchStep
from financial_agent.research.procedure.templates import PROCEDURE_TEMPLATES

# 焦点 → 候选步骤 id（step library 键，非 question_type）
_FOCUS_STEP_IDS: dict[str, tuple[str, ...]] = {
    # financial_quality 为辅助计算步，默认 should（见下方补入），不升 must
    "growth": ("historical_growth",),
    "profitability": ("profitability",),
    "valuation": ("historical_growth", "valuation"),
    "risk": ("risk_analysis",),
    "business_quality": ("business_overview",),
    "competition": ("competition_landscape",),
    "peer_comparison": (
        "entity_alignment",
        "financial_metrics_matrix",
        "profitability_comparison",
        "valuation_comparison",
        "difference_analysis",
    ),
    "financials": ("historical_growth",),
}

# topic / metric 名 → 补步（topic 仅在焦点相关时强补，避免 risk 输入拖出 competition）
_KEY_STEP_IDS: dict[str, tuple[str, ...]] = {
    "risk": ("risk_analysis",),
    "policy": ("risk_analysis",),
    "industry_change": ("risk_analysis",),
    "competition": ("competition_landscape",),
    "business_quality": ("business_overview",),
    "industry": ("business_overview",),
    "revenue": ("historical_growth",),
    "net_profit": ("historical_growth",),
    "gross_margin": ("profitability",),
    "net_margin": ("profitability",),
    "roe": ("profitability",),
    "revenue_growth": ("financial_quality",),
    "cagr": ("financial_quality",),
    "earnings_growth": ("financial_quality",),
    "pe": ("valuation",),
    "pb": ("valuation",),
    "eps": ("historical_growth", "valuation"),
}

# 财务类焦点：仅在此集合内才根据 metric key 补财务步（纯 risk/competition 不被 schema metric 拖偏）
_FINANCIAL_FOCUS = frozenset(
    {"growth", "profitability", "valuation", "financials", "peer_comparison"}
)
_TOPIC_KEYS = frozenset(
    {"risk", "policy", "competition", "business_quality", "industry", "industry_change"}
)

_TASK_TYPE_RANK = {
    "research": 0,
    "retrieval": 1,
    "calculation": 2,
    "valuation": 3,
    "analysis": 4,
    "financial_analysis": 4,
}

_INVESTMENT_QTYPES = frozenset(
    {
        "company_investment_analysis",
        "investment_analysis",
    }
)
_INVESTMENT_QUAL_MUST = (
    "business_overview",
    "competition_landscape",
    "risk_analysis",
)


def _is_investment_shape(focus: list[str], question_type: str | None) -> bool:
    """投资研究形态：显式 investment 题型，或估值+增长/盈利组合。"""
    q = str(question_type or "").strip().lower()
    if q in _INVESTMENT_QTYPES:
        return True
    fl = set(focus)
    return "valuation" in fl and bool(fl & {"growth", "profitability"})


def build_step_library() -> dict[str, ResearchStep]:
    """从既有模板收集步骤定义；按优先序首次写入，避免 competition 模板污染依赖边。"""
    library: dict[str, ResearchStep] = {}
    preferred = (
        "company_investment_analysis",
        "peer_comparison",
        "growth_analysis",
        "profitability_analysis",
        "valuation_analysis",
        "competition_analysis",
        "financials_analysis",
    )
    for key in preferred:
        for step in PROCEDURE_TEMPLATES.get(key) or []:
            if step.id not in library:
                library[step.id] = ResearchStep.model_validate(step.model_dump())
    for steps in PROCEDURE_TEMPLATES.values():
        for step in steps:
            if step.id not in library:
                library[step.id] = ResearchStep.model_validate(step.model_dump())
    return library


def _clone(step: ResearchStep) -> ResearchStep:
    return ResearchStep.model_validate(step.model_dump())


def _infer_focus(
    focus_areas: list[str] | None,
    *,
    framework: dict[str, Any] | None,
    schema_topics: list[str],
    schema_metrics: list[str],
    has_peers: bool,
) -> list[str]:
    """推导焦点：优先显式 focus_areas / 框架维度名；不把 schema topic 全量升格为焦点。"""
    del schema_topics  # topic 补步由 keys 循环按焦点门控处理
    focus = [str(f).strip().lower() for f in (focus_areas or []) if str(f).strip()]
    if not focus and framework:
        for dim in framework.get("dimensions") or []:
            if isinstance(dim, dict) and dim.get("name"):
                focus.append(str(dim["name"]).strip().lower())
    # 仅有财务 metric、无焦点时给 financials
    if not focus and schema_metrics:
        focus.append("financials")
    if has_peers and "peer_comparison" not in focus:
        focus.append("peer_comparison")
    out: list[str] = []
    for f in focus:
        if f and f not in out:
            out.append(f)
    return out or ["financials"]


def compose_steps_from_focus(
    *,
    focus_areas: list[str] | None = None,
    framework: dict[str, Any] | None = None,
    requirement_keys: list[str] | None = None,
    has_compare_entities: bool = False,
    library: dict[str, ResearchStep] | None = None,
    question_type: str | None = None,
) -> list[ResearchStep]:
    """根据焦点与 requirement 键组合步骤；返回深拷贝列表（含依赖边）。"""
    lib = library or build_step_library()
    keys = [str(k).strip().lower() for k in (requirement_keys or []) if str(k).strip()]
    topics = [k for k in keys if k in _TOPIC_KEYS]
    metrics = [k for k in keys if k not in topics]
    focus = _infer_focus(
        focus_areas,
        framework=framework,
        schema_topics=topics,
        schema_metrics=metrics,
        has_peers=has_compare_entities,
    )
    qtype = str(
        question_type
        or (framework or {}).get("question_type")
        or ""
    ).strip().lower()
    financial_focus = bool(set(focus) & _FINANCIAL_FOCUS)
    investment_shape = _is_investment_shape(focus, qtype)

    selected_ids: list[str] = []
    must_ids: set[str] = set()

    def _add(sid: str, *, as_must: bool) -> None:
        if sid not in lib:
            return
        if sid not in selected_ids:
            selected_ids.append(sid)
        if as_must:
            must_ids.add(sid)

    for f in focus:
        for sid in _FOCUS_STEP_IDS.get(f, ()):
            _add(sid, as_must=True)
    for key in keys:
        is_topic = key in _TOPIC_KEYS
        if key in {"risk", "policy", "industry_change"} and "risk" not in focus and key not in focus:
            # 投资形态仍允许后续强制 must 步补齐
            if not investment_shape:
                continue
        if key == "competition" and "competition" not in focus and "peer_comparison" not in focus:
            if not investment_shape:
                continue
        if key in {"business_quality", "industry"} and "business_quality" not in focus:
            if not investment_shape:
                continue
        # 非 topic metric：无财务类焦点时不补（避免 risk-only 问句跑出财务两步）
        if not is_topic and not financial_focus:
            continue
        for sid in _KEY_STEP_IDS.get(key, ()):
            as_must = any(sid in _FOCUS_STEP_IDS.get(f, ()) for f in focus) or key in focus
            _add(sid, as_must=as_must)

    # 投资研究：强制商业/竞争/风险定性 must 步
    if investment_shape:
        for sid in _INVESTMENT_QUAL_MUST:
            _add(sid, as_must=True)

    # 估值依赖财务基线
    if "valuation" in selected_ids:
        _add("historical_growth", as_must="valuation" in must_ids or "growth" in focus)

    # 财务质量：有增长/盈利基线时以 should 纳入（不阻塞下游）
    if any(sid in selected_ids for sid in ("historical_growth", "profitability")):
        _add("financial_quality", as_must=False)

    if not selected_ids:
        return []

    # 依赖：保留库内边（两端均选中）；再补少量隐式基线边
    steps: list[ResearchStep] = []
    selected_set = set(selected_ids)
    for sid in selected_ids:
        step = _clone(lib[sid])
        deps = [d for d in (step.depends_on or []) if d in selected_set and d != sid]
        # 隐式基线：估值/计算步依赖财务检索；盈利依赖增长事实
        if sid == "valuation" and "historical_growth" in selected_set:
            deps.append("historical_growth")
        if sid == "profitability" and "historical_growth" in selected_set:
            deps.append("historical_growth")
        if sid == "financial_quality":
            for base in ("historical_growth", "profitability"):
                if base in selected_set:
                    deps.append(base)
        if sid in {"profitability_comparison", "valuation_comparison", "difference_analysis"}:
            if "financial_metrics_matrix" in selected_set:
                deps.append("financial_metrics_matrix")
        # 去掉未选中的竞争步误依赖（库合并可能带上）
        deps = [d for d in dict.fromkeys(deps) if d in selected_set and d != sid]
        priority = "must" if sid in must_ids else "should"
        steps.append(
            step.model_copy(
                update={
                    "depends_on": deps,
                    "priority": priority,
                    "required": priority == "must",
                }
            )
        )
    return steps


__all__ = [
    "build_step_library",
    "compose_steps_from_focus",
]
