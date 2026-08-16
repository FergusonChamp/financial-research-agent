"""LLM 节点的声明式 ContextPolicy。"""

from __future__ import annotations

from collections.abc import Mapping

from financial_agent.context.contracts import (
    ContextSource,
    ContextSpec,
    NodeContextPolicy,
)


def _needs_calculations(source: ContextSource) -> bool:
    intent = source.state.get("intent") or {}
    focus = (
        set(intent.get("focus_areas") or [])
        if isinstance(intent, Mapping)
        else set()
    )
    framework = source.state.get("research_framework") or {}
    dims = {
        str(d.get("name") or "")
        for d in (framework.get("dimensions") or [])
        if isinstance(d, Mapping)
    }
    if focus & {"growth", "profitability", "financials", "valuation", "peer_comparison"}:
        return True
    if dims & {"growth", "profitability", "valuation", "financials"}:
        return True
    query = str(source.state.get("query") or "")
    return any(k in query for k in ("盈利", "增长", "估值", "财务", "利润", "营收", "对比"))


def _not_needs_calculations(source: ContextSource) -> bool:
    return not _needs_calculations(source)


def _has_planning_history(source: ContextSource) -> bool:
    return bool(
        source.state.get("unanswered_aspects")
        or source.state.get("_planner_repair_hint")
        or source.state.get("replan_advice")
        or int(source.state.get("replan_count") or 0) > 0
    )


INTENT_PLANNER_CONTEXT_POLICY = NodeContextPolicy(
    name="intent_planner",
    budget_chars=7000,
    required=(
        ContextSpec("question", "question", "input", 100, max_chars=1000),
        ContextSpec("entity", "entity", "entity", 90, max_chars=900),
        ContextSpec("time_range", "time_range", "constraint", 85, max_chars=400),
        ContextSpec(
            "research_capabilities",
            "research_capabilities",
            "capability",
            82,
            max_chars=1200,
        ),
        ContextSpec(
            "capabilities",
            "capabilities",
            "capability",
            80,
            max_chars=800,
        ),
        ContextSpec(
            "planning_history",
            "planning_history",
            "history",
            95,
            max_chars=2000,
            when=_has_planning_history,
        ),
    ),
    optional=(
        ContextSpec("constraints", "user_constraints", "constraint", 70, max_chars=700),
    ),
    forbidden=frozenset(
        {
            "evidence",
            "evidence_summary",
            "facts",
            "calculations",
            "candidate_answer",
            "verification",
            "retrieval",
            "tool",
            "memory",
            "system",
            "plan_summary",
            "research_procedure",
            "requirement_schema",
        }
    ),
)


PLANNER_CONTEXT_POLICY = NodeContextPolicy(
    name="planner",
    budget_chars=6000,
    required=(
        ContextSpec("question", "question", "input", 100, max_chars=800),
        ContextSpec(
            "research_framework",
            "research_framework",
            "requirement",
            98,
            max_chars=1800,
        ),
        ContextSpec(
            "requirement_schema",
            "requirement_schema",
            "requirement",
            96,
            max_chars=1600,
        ),
        ContextSpec(
            "capability_plan",
            "capability_plan",
            "capability",
            94,
            max_chars=1200,
        ),
        ContextSpec(
            "research_procedure",
            "research_procedure",
            "procedure",
            93,
            max_chars=1400,
        ),
        ContextSpec("entity", "entity", "entity", 90, max_chars=900),
        ContextSpec("time_range", "time_range", "constraint", 85, max_chars=400),
        ContextSpec(
            "research_capabilities",
            "research_capabilities",
            "capability",
            82,
            max_chars=900,
        ),
        ContextSpec(
            "capabilities",
            "capabilities",
            "capability",
            80,
            max_chars=800,
        ),
        ContextSpec(
            "planning_history",
            "planning_history",
            "history",
            92,
            max_chars=1000,
            when=_has_planning_history,
        ),
    ),
    optional=(
        ContextSpec("constraints", "user_constraints", "constraint", 75, max_chars=700),
        ContextSpec(
            "intent_requirements",
            "intent_requirements",
            "requirement",
            70,
            max_chars=800,
        ),
    ),
    forbidden=frozenset(
        {
            "evidence",
            "evidence_summary",
            "facts",
            "calculations",
            "candidate_answer",
            "verification",
            "retrieval",
            "tool",
            "memory",
            "system",
        }
    ),
)


REPORT_CONTEXT_POLICY = NodeContextPolicy(
    name="report",
    budget_chars=16000,
    required=(
        ContextSpec("question", "question", "input", 100, max_chars=1000),
        ContextSpec(
            "research_framework",
            "research_framework",
            "requirement",
            95,
            max_chars=1200,
        ),
        ContextSpec(
            "requirement_schema",
            "requirement_schema",
            "requirement",
            93,
            max_chars=1200,
        ),
        ContextSpec(
            "facts",
            "facts",
            "evidence",
            90,
            max_chars=5000,
            options={"max_items": 40},
        ),
        ContextSpec(
            "calculations",
            "calculations",
            "calculation",
            85,
            max_chars=3000,
            options={"max_items": 12},
            when=_needs_calculations,
        ),
        ContextSpec("plan_summary", "plan_summary", "plan", 80, max_chars=1200),
    ),
    optional=(
        ContextSpec(
            "analysis_signals",
            "analysis_signals",
            "analysis",
            88,
            max_chars=3500,
            options={"max_items": 16},
        ),
        ContextSpec(
            "calculations",
            "calculations",
            "calculation",
            85,
            max_chars=3000,
            options={"max_items": 12},
            when=_not_needs_calculations,
        ),
        ContextSpec(
            "research_drivers",
            "research_drivers",
            "analysis",
            87,
            max_chars=2200,
            options={"max_items": 10},
        ),
        ContextSpec(
            "research_thesis",
            "research_thesis",
            "analysis",
            86,
            max_chars=2200,
        ),
        ContextSpec(
            "counter_check",
            "counter_check",
            "analysis",
            82,
            max_chars=1400,
        ),
        ContextSpec(
            "scenarios",
            "scenarios",
            "analysis",
            78,
            max_chars=2200,
            options={"max_items": 3},
        ),
        ContextSpec(
            "evidence_annotations",
            "evidence_annotations",
            "evidence",
            72,
            max_chars=1800,
            options={"max_items": 12},
        ),
        ContextSpec(
            "claims",
            "claims",
            "claim",
            75,
            max_chars=2500,
            options={"max_items": 20},
        ),
        ContextSpec(
            "limitations",
            "limitations",
            "constraint",
            70,
            max_chars=1800,
        ),
        ContextSpec(
            "capability_plan",
            "capability_plan",
            "capability",
            65,
            max_chars=1000,
        ),
        ContextSpec(
            "research_procedure",
            "research_procedure",
            "procedure",
            64,
            max_chars=1200,
        ),
        # 原始 Evidence 降级为可选短摘要
        ContextSpec(
            "evidence_summary",
            "evidence_summary",
            "evidence",
            55,
            max_chars=1500,
            options={"max_items": 8},
        ),
    ),
    forbidden=frozenset(
        {
            "capabilities",
            "research_capabilities",
            "planning_history",
            "candidate_answer",
            "verification",
            "retrieval_query",
            "memory",
            "tool",
            "system",
        }
    ),
)


QUALITY_GATE_CONTEXT_POLICY = NodeContextPolicy(
    name="quality_gate",
    budget_chars=12000,
    required=(
        # question + report 最高优先，超预算时最后被裁
        ContextSpec("question", "question", "input", 100, max_chars=1000),
        ContextSpec(
            "candidate_answer",
            "candidate_answer",
            "answer",
            99,
            max_chars=4500,
            options={"max_sections": 10, "section_chars": 700},
        ),
        ContextSpec(
            "facts_coverage",
            "facts_coverage",
            "verification",
            88,
            max_chars=1200,
        ),
        ContextSpec(
            "verification",
            "verification",
            "verification",
            85,
            max_chars=1200,
        ),
        ContextSpec(
            "requirement_schema",
            "requirement_schema",
            "requirement",
            70,
            max_chars=1000,
        ),
        ContextSpec(
            "capability_plan",
            "capability_plan",
            "capability",
            65,
            max_chars=800,
        ),
        ContextSpec(
            "research_procedure",
            "research_procedure",
            "procedure",
            60,
            max_chars=900,
        ),
    ),
    optional=(
        ContextSpec(
            "claims",
            "claims",
            "claim",
            55,
            max_chars=1200,
            options={"max_items": 12},
        ),
        ContextSpec(
            "user_requirements",
            "user_requirements",
            "requirement",
            50,
            max_chars=600,
        ),
    ),
    forbidden=frozenset(
        {
            "plan",
            "plan_summary",
            "capabilities",
            "research_capabilities",
            "planning_history",
            "retrieval_context",
            "memory",
            "tool",
            "system",
            "evidence",
            "evidence_summary",
        }
    ),
)


NODE_CONTEXT_POLICIES: dict[str, NodeContextPolicy] = {
    "intent_planner": INTENT_PLANNER_CONTEXT_POLICY,
    "planner": PLANNER_CONTEXT_POLICY,
    "report": REPORT_CONTEXT_POLICY,
    "quality_gate": QUALITY_GATE_CONTEXT_POLICY,
}

__all__ = [
    "INTENT_PLANNER_CONTEXT_POLICY",
    "NODE_CONTEXT_POLICIES",
    "PLANNER_CONTEXT_POLICY",
    "QUALITY_GATE_CONTEXT_POLICY",
    "REPORT_CONTEXT_POLICY",
]
