"""LLM Intent Solution：规范化与规则回退。"""

from __future__ import annotations

import json
import re
from typing import Any

from financial_agent.planner.intent import infer_focus_areas
from financial_agent.research.framework import infer_question_type_for_framework

_ALLOWED_FOCUS = frozenset(
    {
        "competition",
        "business_quality",
        "growth",
        "profitability",
        "valuation",
        "risk",
        "financials",
        "bank_metrics",
        "peer_comparison",
    }
)

_QUESTION_TYPE_ALIASES: dict[str, str] = {
    "investment_analysis": "company_investment_analysis",
    "company_investment_analysis": "company_investment_analysis",
    "financials_analysis": "financials_analysis",
    "growth_analysis": "growth_analysis",
    "profitability_analysis": "profitability_analysis",
    "valuation_analysis": "valuation_analysis",
    "competition_analysis": "competition_analysis",
    "peer_comparison": "peer_comparison",
    "single_company_research": "financials_analysis",
}


_DIRECT_HINTS = (
    "你好",
    "您好",
    "谢谢",
    "什么是PE",
    "什么是市盈率",
    "PE是什么",
    "如何理解",
)


def extract_json_object(text: str) -> dict[str, Any]:
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        raise ValueError("模型输出中未找到 JSON 对象")
    data = json.loads(m.group(0))
    if not isinstance(data, dict):
        raise ValueError("JSON 根节点必须是 object")
    return data


def normalize_intent_solution(
    raw: dict[str, Any] | None,
    *,
    query: str,
    compare_entities: list[Any] | None = None,
) -> dict[str, Any]:
    """规范化 Intent Solution；缺省时回退规则推断。"""
    data = dict(raw or {})
    focus = [
        str(x).strip()
        for x in (data.get("focus_areas") or [])
        if str(x).strip() in _ALLOWED_FOCUS
    ]
    if not focus:
        focus = [f for f in infer_focus_areas(query) if f in _ALLOWED_FOCUS]
    qtype_raw = str(data.get("question_type") or "").strip()
    qtype = _QUESTION_TYPE_ALIASES.get(qtype_raw) or infer_question_type_for_framework(
        query, focus_areas=focus, compare_entities=compare_entities
    )
    qtype = _QUESTION_TYPE_ALIASES.get(qtype, qtype)
    needs = data.get("needs_research")
    if needs is None:
        needs = True
    needs_research = bool(needs)
    direct = str(data.get("direct_answer") or "").strip()
    if not needs_research and not direct:
        direct = "当前问题无需公司研究流水线；请补充具体公司与研究问题。"
    outline = data.get("research_outline")
    if not isinstance(outline, dict):
        outline = {
            "dimensions": [],
            "metrics": [],
            "peers_needed": bool(compare_entities)
            or "peer_comparison" in focus
            or "对比" in (query or ""),
            "analysis_focus": str(data.get("goal") or query or "")[:200],
        }
    suggested_tasks: list[dict[str, Any]] = []
    for item in data.get("suggested_tasks") or []:
        if isinstance(item, dict) and (item.get("goal") or item.get("aspect")):
            suggested_tasks.append(
                {
                    "goal": str(item.get("goal") or "").strip(),
                    "aspect": str(item.get("aspect") or "").strip(),
                }
            )
        elif isinstance(item, str) and item.strip():
            suggested_tasks.append({"goal": item.strip(), "aspect": ""})
    priority_gaps = [
        str(x).strip() for x in (data.get("priority_gaps") or []) if str(x).strip()
    ]
    return {
        "needs_research": needs_research,
        "question_type": qtype,
        "focus_areas": focus,
        "goal": str(data.get("goal") or query or "").strip() or query,
        "horizon": str(data.get("horizon") or "default").strip() or "default",
        "research_outline": {
            "dimensions": [
                str(x) for x in (outline.get("dimensions") or []) if str(x).strip()
            ],
            "metrics": [
                str(x) for x in (outline.get("metrics") or []) if str(x).strip()
            ],
            "peers_needed": bool(outline.get("peers_needed")),
            "analysis_focus": str(outline.get("analysis_focus") or "")[:400],
        },
        "direct_answer": direct,
        "priority_gaps": priority_gaps,
        "suggested_tasks": suggested_tasks,
    }


def rule_intent_solution(
    query: str,
    *,
    compare_entities: list[Any] | None = None,
) -> dict[str, Any]:
    """无 LLM 时的规则意图方案。"""
    q = (query or "").strip()
    # 极短寒暄 / 纯概念：可跳过 research
    if q and (
        any(h in q for h in _DIRECT_HINTS)
        and not any(k in q for k in ("公司", "股票", "年报", "估值", "营收", "分析"))
    ):
        return normalize_intent_solution(
            {
                "needs_research": False,
                "question_type": "financials_analysis",
                "focus_areas": [],
                "goal": q,
                "direct_answer": (
                    "这是一般性金融概念问题，无需拉取公司研报数据。"
                    "如需公司研究，请提供公司名称与具体分析目标。"
                ),
            },
            query=query,
            compare_entities=compare_entities,
        )
    focus = infer_focus_areas(query)
    qtype = infer_question_type_for_framework(
        query, focus_areas=focus, compare_entities=compare_entities
    )
    return normalize_intent_solution(
        {
            "needs_research": True,
            "question_type": qtype,
            "focus_areas": focus,
            "goal": query,
            "horizon": "3y" if "三年" in q else "default",
            "research_outline": {
                "dimensions": list(focus),
                "metrics": [],
                "peers_needed": bool(compare_entities) or "peer_comparison" in focus,
                "analysis_focus": query[:200],
            },
        },
        query=query,
        compare_entities=compare_entities,
    )


__all__ = [
    "extract_json_object",
    "normalize_intent_solution",
    "rule_intent_solution",
]
