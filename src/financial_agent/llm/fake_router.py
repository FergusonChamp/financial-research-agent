"""测试用 FakeModelRouter：返回可控 Intent / Plan / Report / Gate JSON。"""

from __future__ import annotations

import json
import re
from typing import Any

from agent_base.llm.types import ChatMessage, ChatResult, Role

_COMPANIES = [
    ("贵州茅台", "600519"),
    ("宁德时代", "300750"),
    ("比亚迪", "002594"),
]


def _detect_entity(text: str) -> tuple[str, str]:
    for name, ticker in _COMPANIES:
        if name in text or ticker in text:
            return name, ticker
    m = re.search(r'"name"\s*:\s*"([^"]+)"', text)
    if m:
        name = m.group(1)
        for n, t in _COMPANIES:
            if n == name:
                return n, t
        return name, ""
    return "", ""


class FakeModelRouter:
    """不访问真实 API；按 prompt 关键词返回不同 JSON。"""

    def __init__(
        self,
        plan_override: dict[str, Any] | None = None,
        answerability_override: dict[str, Any] | None = None,
        report_override: dict[str, Any] | None = None,
        intent_override: dict[str, Any] | None = None,
        *,
        fail_answerability: bool = False,
        fail_report: bool = False,
        fail_intent: bool = False,
    ) -> None:
        self.plan_override = plan_override
        self.answerability_override = answerability_override
        self.report_override = report_override
        self.intent_override = intent_override
        self.fail_answerability = fail_answerability
        self.fail_report = fail_report
        self.fail_intent = fail_intent
        self.calls: list[list[ChatMessage]] = []

    async def achat(
        self,
        alias: str,
        messages: list[ChatMessage],
        **kwargs: Any,
    ) -> ChatResult:
        _ = alias, kwargs
        self.calls.append(list(messages))
        text = " ".join(str(m.content or "") for m in messages)

        # Intent 优先（replan context 也可能含 suggested_retrieval_goals）
        if "意图与方案规划" in text or (
            "needs_research" in text and "research_outline" in text
        ):
            if self.fail_intent:
                raise RuntimeError("fake_intent_failure")
            if self.intent_override is not None:
                payload = dict(self.intent_override)
            else:
                # 只用最后一条 USER 内容推断，避免 capabilities 目录关键词污染
                user_parts = [
                    str(m.content or "")
                    for m in messages
                    if getattr(m, "role", None) == Role.USER
                    or str(getattr(m, "role", "")) == "user"
                ]
                q = user_parts[-1] if user_parts else text
                # 从 [input:question] 块提取原问
                m_q = re.search(
                    r"\[input:question\]\s*\n(.*?)(?:\n\n\[|\Z)", q, re.S
                )
                if m_q:
                    q = m_q.group(1).strip()
                direct = any(
                    h in q for h in ("你好", "什么是PE", "什么是市盈率", "PE是什么", "什么是市盈率PE")
                ) and not any(k in q for k in ("茅台", "宁德", "公司", "投资价值"))
                if direct:
                    payload = {
                        "needs_research": False,
                        "question_type": "financials_analysis",
                        "focus_areas": [],
                        "goal": "概念解释",
                        "horizon": "default",
                        "research_outline": {
                            "dimensions": [],
                            "metrics": [],
                            "peers_needed": False,
                            "analysis_focus": "",
                        },
                        "direct_answer": "PE（市盈率）是股价相对每股收益的倍数，无需公司研究流水线即可解释。",
                        "priority_gaps": [],
                        "suggested_tasks": [],
                    }
                else:
                    focus = ["financials"]
                    qtype = "financials_analysis"
                    if any(k in q for k in ("投资价值", "估值", "值不值得")):
                        focus = ["growth", "profitability", "valuation", "risk"]
                        qtype = "company_investment_analysis"
                    elif "对比" in q or "比较" in q:
                        focus = ["profitability", "peer_comparison"]
                        qtype = "peer_comparison"
                    elif "风险" in q or "处罚" in q or "监管" in q:
                        focus = ["risk"]
                        qtype = "financials_analysis"
                    elif "增长" in q or "成长" in q:
                        focus = ["growth"]
                        qtype = "growth_analysis"
                    elif "盈利" in q or "毛利" in q or "净利" in q:
                        focus = ["profitability"]
                        qtype = "profitability_analysis"
                    elif "竞争" in q:
                        focus = ["competition"]
                        qtype = "competition_analysis"
                    payload = {
                        "needs_research": True,
                        "question_type": qtype,
                        "focus_areas": focus,
                        "goal": "围绕用户问题开展研究",
                        "horizon": "3y" if "三年" in q else "default",
                        "research_outline": {
                            "dimensions": list(focus),
                            "metrics": [],
                            "peers_needed": "对比" in q or "比较" in q,
                            "analysis_focus": "回答用户问题",
                        },
                        "direct_answer": "",
                        "priority_gaps": [],
                        "suggested_tasks": [],
                    }
                    # replan advice 透传
                    if "replan_advice" in text or "suggested_retrieval_goals" in text:
                        payload["priority_gaps"] = ["general"]
                        payload["suggested_tasks"] = [
                            {"goal": "按质量门控建议补充检索", "aspect": "general"}
                        ]
            return ChatResult(
                message=ChatMessage(
                    role=Role.ASSISTANT,
                    content=json.dumps(payload, ensure_ascii=False),
                ),
                model="fake",
            )

        if "质量门控裁判" in text:
            if self.fail_answerability:
                raise RuntimeError("fake_answerability_failure")
            if self.answerability_override is not None:
                payload = dict(self.answerability_override)
            else:
                payload = {
                    "answered": True,
                    "unanswered_aspects": [],
                    "suggested_retrieval_goals": [],
                    "reason": "fake_covered",
                }
            return ChatResult(
                message=ChatMessage(
                    role=Role.ASSISTANT,
                    content=json.dumps(payload, ensure_ascii=False),
                ),
                model="fake",
            )

        if "资深金融分析师" in text or '"executive_summary"' in text:
            if self.fail_report:
                raise RuntimeError("fake_report_failure")
            payload = dict(
                self.report_override
                or {
                    "title": "研究报告",
                    "executive_summary": "基于已提供证据形成结论。",
                    "sections": [
                        {
                            "title": "问题回答",
                            "content": "已根据证据回答用户问题。",
                            "claims": [],
                        }
                    ],
                    "limitations": [],
                    "unanswered_aspects": [],
                }
            )
            return ChatResult(
                message=ChatMessage(
                    role=Role.ASSISTANT,
                    content=json.dumps(payload, ensure_ascii=False),
                ),
                model="fake",
            )

        entity, ticker = _detect_entity(text)

        if self.plan_override is not None:
            payload = dict(self.plan_override)
            payload.setdefault("entity", entity)
            payload.setdefault("ticker", ticker)
        elif "跳过估值" in text or "只要财务" in text:
            payload = {
                "entity": entity,
                "ticker": ticker,
                "period": "2021-2024",
                "tasks": [
                    {
                        "id": "financial_report",
                        "type": "retrieval",
                        "goal": "获取年报",
                        "depends": [],
                        "required_tools": ["financial_retrieval"],
                        "retrieval_filters": {
                            "company": entity,
                            "ticker": ticker,
                            "period": "2021-2024",
                            "document_type": ["annual_report", "announcement"],
                        },
                        "completion_criteria": ["evidence"],
                    },
                    {
                        "id": "financial_metrics",
                        "type": "calculation",
                        "goal": "计算成长指标",
                        "depends": ["financial_report"],
                        "required_tools": ["financial_calculator"],
                        "metrics": ["revenue_growth", "cagr"],
                        "completion_criteria": ["calc"],
                    },
                ],
                "execution_order": ["financial_report", "financial_metrics"],
            }
        else:
            payload = {
                "entity": entity,
                "ticker": ticker,
                "period": "2021-2024",
                "tasks": [
                    {
                        "id": "financial_report",
                        "type": "retrieval",
                        "goal": "获取年报与公告",
                        "depends": [],
                        "required_tools": ["financial_retrieval"],
                        "retrieval_filters": {
                            "company": entity,
                            "ticker": ticker,
                            "period": "2021-2024",
                            "document_type": ["annual_report", "announcement"],
                        },
                        "completion_criteria": ["evidence"],
                    },
                    {
                        "id": "financial_metrics",
                        "type": "calculation",
                        "goal": "计算财务指标",
                        "depends": ["financial_report"],
                        "required_tools": ["financial_calculator"],
                        "metrics": ["revenue_growth", "cagr", "margin"],
                        "completion_criteria": ["calc"],
                    },
                    {
                        "id": "valuation",
                        "type": "valuation",
                        "goal": "PE/PB 估值",
                        "depends": ["financial_metrics"],
                        "required_tools": ["financial_calculator"],
                        "metrics": ["pe", "pb"],
                        "completion_criteria": ["calc"],
                    },
                ],
                "execution_order": [
                    "financial_report",
                    "financial_metrics",
                    "valuation",
                ],
            }
        content = json.dumps(payload, ensure_ascii=False)
        return ChatResult(
            message=ChatMessage(role=Role.ASSISTANT, content=content),
            model="fake",
        )
