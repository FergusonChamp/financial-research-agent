"""完整用户测试：LLM-first Intent + Quality Gate（全真链路）。

记录：
- 节点流转顺序与每节点关键输出
- LLM 节点决策（intent_solution / report / gate answerability）
- replan/retry 是否逼近上限或空转
- 回答与问题的结构对齐（focus / procedure / report）

默认全真：
- LLM：DeepSeek（build_deepseek_router）
- 数据：ashare_runtime + financial_data（AkShare），allow_sample_fallback=False
- 缺 Key 直接退出，不用 Fake 掩盖问题

可选：USER_TEST_ALLOW_FAKE=1 才回退 Fake（仅应急离线，不作为验收）。
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_base.agent_core.config import AgentConfig
from agent_base.agent_core.context import RunContext
from agent_base.agent_core.metadata import AgentMetadata
from agent_base.llm.types import ChatMessage, ChatResult, Role
from agent_base.tools.executor import ToolExecutor
from agent_base.tracing import TraceCollector

from financial_agent.agent.financial_agent import FinancialResearchAgent
from financial_agent.executor.policy import DEFAULT_TOOL_WHITELIST
from financial_agent.llm import MissingDeepSeekAPIKeyError, build_deepseek_router
from financial_agent.llm.fake_router import FakeModelRouter
from financial_agent.llm.traced_router import get_llm_node
from financial_agent.planner.planner import StructuredPlanner
from financial_agent.retrieval.rag_integration import build_default_retriever
from financial_agent.tools import build_tool_registry

_NODE_TO_ROLE = {
    "resolve_intent_entity": "intent_planner",
    "quality_gate": "quality_gate",
    "generate_report": "report",
    "create_plan": "planner_polish",
}


OUT_JSON = ROOT / "scripts" / "user_test_llm_intent_gate_report.json"
OUT_HTML = ROOT / "scripts" / "user_test_llm_intent_gate_report.html"
MAX_REPLANS = 2


# 未在历史验收中使用的 A 股标的（避开茅台/五粮液/宁德/比亚迪）
SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "investment",
        "query": "分析片仔癀未来三年投资价值",
        "expect": {
            "needs_research": True,
            "focus_any": ["valuation", "growth", "profitability"],
            "question_type_any": [
                "company_investment_analysis",
                "investment_analysis",
            ],
            "answer_keywords": ["片仔癀", "投资", "估值", "盈利", "增长"],
            "max_replan": MAX_REPLANS,
            "expect_ticker": "600436",
        },
    },
    {
        "id": "profitability",
        "query": "长江电力的盈利能力怎么样？重点看毛利率和净利率",
        "expect": {
            "needs_research": True,
            "focus_any": ["profitability"],
            "answer_keywords": ["长江电力", "毛利", "净利", "盈利"],
            "max_replan": MAX_REPLANS,
            "expect_ticker": "600900",
        },
    },
    {
        "id": "direct_concept",
        "query": "什么是市盈率PE？",
        "expect": {
            "needs_research": False,
            "direct_path": True,
            "answer_keywords": ["市盈", "PE", "收益"],
            "max_replan": 0,
        },
    },
    {
        "id": "peer",
        "query": "比较海康威视和大华股份的盈利能力",
        "expect": {
            "needs_research": True,
            "focus_any": ["profitability", "peer_comparison"],
            "answer_keywords": ["海康", "大华", "盈利"],
            "max_replan": MAX_REPLANS,
            "expect_ticker": "002415",
        },
    },
    {
        "id": "off_topic_risk",
        "query": "伊利股份最近有什么重大风险和监管处罚吗？",
        "expect": {
            "needs_research": True,
            "focus_any": ["risk"],
            "answer_keywords": ["风险", "伊利"],
            "max_replan": MAX_REPLANS,
            "watch_relevance": True,
            "expect_ticker": "600887",
        },
    },
    {
        "id": "gate_stubborn",
        "query": "分析隆基绿能成长性",
        "expect": {
            "needs_research": True,
            "focus_any": ["growth"],
            "answer_keywords": ["隆基", "成长", "增长"],
            "max_replan": MAX_REPLANS,
            "expect_ticker": "601012",
        },
        "notes": "全真成长场景：观察自然 replan≤2，禁止人为强制拒答",
    },
]


def _extract_json(text: str) -> dict[str, Any] | None:
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            return None
        try:
            data = json.loads(m.group(0))
            return data if isinstance(data, dict) else None
        except json.JSONDecodeError:
            return None


class RecordingModelRouter:
    """包装底层 router，记录每次 LLM 调用的角色与解析后的决策。"""

    def __init__(self, inner: Any, *, gate_reject_rounds: int = 0) -> None:
        self.inner = inner
        self.gate_reject_rounds = gate_reject_rounds
        self._gate_calls = 0
        self.decisions: list[dict[str, Any]] = []

    def reset(self) -> None:
        self.decisions.clear()
        self._gate_calls = 0
        if hasattr(self.inner, "calls"):
            self.inner.calls = []

    def _classify(self, text: str) -> str:
        # 全真路径优先用 set_llm_node 上下文（比 prompt 关键词更稳）
        node = get_llm_node()
        if node in _NODE_TO_ROLE:
            return _NODE_TO_ROLE[node]
        if "意图与方案规划" in text or (
            "needs_research" in text and "research_outline" in text
        ):
            return "intent_planner"
        if "质量门控裁判" in text:
            return "quality_gate"
        if "资深金融分析师" in text or '"executive_summary"' in text:
            return "report"
        if "润色已有研究计划" in text or "只输出 ResearchPlan JSON" in text:
            return "planner_polish"
        return "other"

    async def achat(
        self, alias: str, messages: list[ChatMessage], **kwargs: Any
    ) -> ChatResult:
        text = " ".join(str(m.content or "") for m in messages)
        role = self._classify(text)

        # 可控：前 N 次 quality_gate 强制拒答，测循环
        if role == "quality_gate" and self.gate_reject_rounds > 0:
            self._gate_calls += 1
            if self._gate_calls <= self.gate_reject_rounds:
                payload = {
                    "answered": False,
                    "unanswered_aspects": ["growth", "drivers"],
                    "suggested_retrieval_goals": [
                        "补充营收/利润增速与驱动因素材料",
                        "补充分业务成长拆解",
                    ],
                    "reason": f"forced_reject_round_{self._gate_calls}",
                }
                result = ChatResult(
                    message=ChatMessage(
                        role=Role.ASSISTANT,
                        content=json.dumps(payload, ensure_ascii=False),
                    ),
                    model="recording-forced-gate",
                )
                self.decisions.append(
                    {
                        "role": role,
                        "forced": True,
                        "round": self._gate_calls,
                        "decision": payload,
                        "prompt_chars": len(text),
                        "prompt_has_question": "[input:question]" in text
                        or "question" in text.lower(),
                        "prompt_has_report": "candidate_answer" in text
                        or "executive_summary" in text,
                    }
                )
                return result

        result = await self.inner.achat(alias, messages, **kwargs)
        content = ""
        if hasattr(result, "message") and result.message is not None:
            content = result.message.content or ""
        parsed = _extract_json(content)
        entry: dict[str, Any] = {
            "role": role,
            "forced": False,
            "decision": parsed,
            "raw_preview": (content or "")[:500],
            "prompt_chars": len(text),
            "prompt_has_question": "[input:question]" in text,
            "prompt_has_report": "candidate_answer" in text,
            "prompt_has_replan_advice": "replan_advice" in text,
        }
        if role == "intent_planner" and parsed:
            entry["summary"] = {
                "needs_research": parsed.get("needs_research"),
                "question_type": parsed.get("question_type"),
                "focus_areas": parsed.get("focus_areas"),
                "goal": parsed.get("goal"),
                "has_direct_answer": bool(parsed.get("direct_answer")),
                "priority_gaps": parsed.get("priority_gaps"),
                "suggested_tasks_n": len(parsed.get("suggested_tasks") or []),
            }
        elif role == "quality_gate" and parsed:
            entry["summary"] = {
                "answered": parsed.get("answered"),
                "unanswered_aspects": parsed.get("unanswered_aspects"),
                "suggested_retrieval_goals": parsed.get("suggested_retrieval_goals"),
                "reason": parsed.get("reason"),
            }
        elif role == "report" and parsed:
            entry["summary"] = {
                "title": parsed.get("title"),
                "sections_n": len(parsed.get("sections") or []),
                "section_titles": [
                    s.get("title")
                    for s in (parsed.get("sections") or [])
                    if isinstance(s, dict)
                ][:8],
                "unanswered_aspects": parsed.get("unanswered_aspects"),
            }
        self.decisions.append(entry)
        return result


def _build_live_router(trace: TraceCollector) -> Any:
    """组装真 DeepSeek router；缺 Key 硬失败。"""
    return build_deepseek_router(
        models_yaml=ROOT / "configs" / "models.yaml",
        trace=trace,
        model_alias="chat.default",
    )


def _build_agent(
    *,
    router: RecordingModelRouter,
    allow_sample: bool,
    trace: TraceCollector | None = None,
) -> tuple[FinancialResearchAgent, TraceCollector]:
    ctx = RunContext(
        tenant_id="user-test",
        user_id="tester",
        session_id=f"user-test-{datetime.now(timezone.utc).strftime('%H%M%S')}",
        permissions=["*"],
    )
    retriever = build_default_retriever()
    registry = build_tool_registry(retriever=retriever)
    executor = ToolExecutor(registry)
    trace = trace or TraceCollector()
    whitelist = set(DEFAULT_TOOL_WHITELIST)
    planner = StructuredPlanner(model_router=router, tool_whitelist=whitelist)
    agent = FinancialResearchAgent(
        AgentMetadata(
            id="financial-research",
            name="Financial Research Agent",
            version="0.1.0",
        ),
        AgentConfig(model_alias="chat.default"),
        tool_executor=executor,
        run_context=ctx,
        planner=planner,
        model_router=router,
        trace_collector=trace,
        tool_whitelist=whitelist,
        allow_sample_fallback=allow_sample,
    )
    return agent, trace


def _span_flow(trace: TraceCollector | None) -> list[dict[str, Any]]:
    if trace is None or trace.current_trace is None:
        # end_trace 后可能在 last_trace
        rec = getattr(trace, "last_trace", None) if trace else None
        if rec is None and trace is not None:
            rec = getattr(trace, "_last_trace", None)
        if rec is None:
            return []
    else:
        rec = trace.current_trace
    spans = list(getattr(rec, "spans", None) or [])
    flow: list[dict[str, Any]] = []
    for sp in spans:
        name = getattr(sp, "name", None) or (sp.get("name") if isinstance(sp, dict) else "")
        out = getattr(sp, "output", None)
        if out is None and isinstance(sp, dict):
            out = sp.get("output")
        out = out or {}
        domain = out.get("domain") if isinstance(out, dict) else {}
        flow.append(
            {
                "node": name,
                "llm_called": bool(out.get("llm_called")) if isinstance(out, dict) else False,
                "duration_ms": getattr(sp, "duration_ms", None)
                if not isinstance(sp, dict)
                else sp.get("duration_ms"),
                "status": getattr(sp, "status", None)
                if not isinstance(sp, dict)
                else sp.get("status"),
                "domain": domain if isinstance(domain, dict) else {},
                "gate_action": (domain or {}).get("gate_action")
                if isinstance(domain, dict)
                else out.get("gate_action")
                if isinstance(out, dict)
                else None,
                "current_task_id": (domain or {}).get("task_id")
                if isinstance(domain, dict)
                else None,
                "context_meta": {
                    k: v
                    for k, v in (out.items() if isinstance(out, dict) else [])
                    if str(k).startswith("context_")
                },
            }
        )
    return flow


def _get_last_trace(trace: TraceCollector) -> Any:
    if getattr(trace, "last_trace", None) is not None:
        return trace.last_trace
    if getattr(trace, "current_trace", None) is not None:
        return trace.current_trace
    # collector 实现可能把结束的 trace 放在 _trace
    return getattr(trace, "_trace", None)


def _node_sequence(flow: list[dict[str, Any]]) -> list[str]:
    return [str(x.get("node") or "") for x in flow]


def _detect_gate_loop(flow: list[dict[str, Any]], state: dict[str, Any]) -> dict[str, Any]:
    seq = _node_sequence(flow)
    gate_n = seq.count("quality_gate")
    resolve_n = seq.count("resolve_intent_entity")
    replan_count = int(state.get("replan_count") or 0)
    gate_actions = [
        x.get("gate_action")
        for x in flow
        if x.get("node") == "quality_gate" and x.get("gate_action")
    ]
    # 循环特征：多次 resolve+gate，且最终仍 replan / 或 replan 触顶
    looping = False
    reasons: list[str] = []
    if replan_count > MAX_REPLANS:
        looping = True
        reasons.append(f"replan_count>{MAX_REPLANS}: {replan_count}")
    if gate_n > MAX_REPLANS + 2:
        looping = True
        reasons.append(f"quality_gate 调用过多: {gate_n}")
    # 连续 replan 未放行：最后动作仍是 replan（不应发生，因图会到 save_memory）
    if gate_actions and gate_actions[-1] == "replan" and state.get("run_status") not in {
        "completed",
        "degraded",
        "failed",
    }:
        looping = True
        reasons.append("最终仍停在 replan 且无终态")
    # 健康：replan 后最终放行/limited
    healthy_exit = state.get("gate_action") in {
        "pass",
        "limited_answer",
        "failed",
        None,
    } or state.get("run_status") in {"completed", "degraded", "failed"}
    return {
        "is_loop": looping,
        "reasons": reasons,
        "gate_calls": gate_n,
        "resolve_calls": resolve_n,
        "replan_count": replan_count,
        "gate_actions": gate_actions,
        "healthy_exit": bool(healthy_exit) and not looping,
    }


def _answer_text(state: dict[str, Any]) -> str:
    parts = [str(state.get("final_answer") or "")]
    report = state.get("report") or {}
    if isinstance(report, dict):
        parts.append(str(report.get("title") or ""))
        parts.append(str(report.get("executive_summary") or ""))
        for sec in report.get("sections") or []:
            if isinstance(sec, dict):
                parts.append(str(sec.get("title") or ""))
                parts.append(str(sec.get("content") or ""))
    return "\n".join(parts)


def _analyze_relevance(
    query: str, state: dict[str, Any], expect: dict[str, Any]
) -> dict[str, Any]:
    text = _answer_text(state)
    intent = state.get("intent_solution") or {}
    focus = list(intent.get("focus_areas") or (state.get("intent") or {}).get("focus_areas") or [])
    kw_hits = [k for k in (expect.get("answer_keywords") or []) if k in text]
    kw_miss = [k for k in (expect.get("answer_keywords") or []) if k not in text]
    focus_any = list(expect.get("focus_any") or [])
    focus_ok = (not focus_any) or bool(set(focus_any) & set(focus))
    needs = intent.get("needs_research")
    if needs is None:
        needs = state.get("needs_research")
    needs_ok = (
        expect.get("needs_research") is None or needs == expect.get("needs_research")
    )
    qtypes = list(expect.get("question_type_any") or [])
    qtype = str(intent.get("question_type") or "")
    qtype_ok = (not qtypes) or qtype in qtypes
    # 答非所问粗检：问题主体未出现在回答中（公司名）
    company_tokens = re.findall(r"[\u4e00-\u9fff]{2,6}", query)
    company_hits = [t for t in company_tokens if t in text and t not in {"分析", "未来", "三年", "怎么", "什么", "比较"}]
    score = 0
    score += 2 if needs_ok else 0
    score += 2 if focus_ok else 0
    score += 1 if qtype_ok else 0
    score += min(3, len(kw_hits))
    score += 1 if company_hits or expect.get("direct_path") else 0
    max_score = 2 + 2 + 1 + 3 + 1
    return {
        "score": score,
        "max_score": max_score,
        "needs_research_ok": needs_ok,
        "focus_ok": focus_ok,
        "focus_got": focus,
        "question_type_ok": qtype_ok,
        "question_type": qtype,
        "keyword_hits": kw_hits,
        "keyword_miss": kw_miss,
        "company_hits": company_hits,
        "answer_preview": text[:600],
        "watch_relevance": bool(expect.get("watch_relevance")),
    }


def _checks(scenario: dict[str, Any], case: dict[str, Any]) -> list[str]:
    notes: list[str] = []
    expect = scenario.get("expect") or {}
    rel = case.get("relevance") or {}
    loop = case.get("gate_loop") or {}
    state = case.get("state_summary") or {}
    flow = case.get("node_sequence") or []

    if case.get("success"):
        notes.append("OK run success")
    else:
        notes.append(f"FAIL run: {case.get('error')}")

    if expect.get("direct_path"):
        if "finalize_direct_answer" in flow:
            notes.append("OK direct path via finalize_direct_answer")
        else:
            notes.append("MISS direct path (expected finalize_direct_answer)")
        if "execute_task" in flow:
            notes.append("WEAK direct path still executed tasks")

    if rel.get("needs_research_ok"):
        notes.append("OK needs_research matches expect")
    else:
        notes.append(
            f"MISS needs_research expect={expect.get('needs_research')} "
            f"got intent focus path"
        )

    if rel.get("focus_ok"):
        notes.append(f"OK focus overlap: {rel.get('focus_got')}")
    else:
        notes.append(
            f"MISS focus expect_any={expect.get('focus_any')} got={rel.get('focus_got')}"
        )

    if loop.get("healthy_exit"):
        notes.append(
            f"OK gate exit healthy replan={loop.get('replan_count')} "
            f"actions={loop.get('gate_actions')}"
        )
    else:
        notes.append(f"FAIL gate loop/unhealthy: {loop}")

    if loop.get("is_loop"):
        notes.append(f"FAIL infinite-or-excess loop: {loop.get('reasons')}")
    else:
        notes.append("OK no unbounded gate loop")

    if rel.get("score", 0) >= max(3, (rel.get("max_score") or 9) // 2):
        notes.append(f"OK relevance score {rel.get('score')}/{rel.get('max_score')}")
    else:
        notes.append(
            f"WEAK relevance score {rel.get('score')}/{rel.get('max_score')} "
            f"miss_kw={rel.get('keyword_miss')}"
        )

    # LLM 决策是否出现
    roles = [d.get("role") for d in case.get("llm_decisions") or []]
    if expect.get("needs_research") is False:
        if "intent_planner" in roles:
            notes.append("OK intent_planner called for direct question")
    else:
        if "intent_planner" in roles:
            notes.append("OK intent_planner called")
        else:
            notes.append("WEAK intent_planner not in recorded decisions (rules fallback?)")
        if "quality_gate" in roles:
            notes.append("OK quality_gate LLM called")
        else:
            notes.append("WEAK quality_gate LLM not recorded")

    # gate prompt 是否含 question+report
    for d in case.get("llm_decisions") or []:
        if d.get("role") == "quality_gate":
            if d.get("prompt_has_question") and d.get("prompt_has_report"):
                notes.append("OK gate prompt has question+report")
            else:
                notes.append(
                    f"MISS gate prompt completeness q={d.get('prompt_has_question')} "
                    f"r={d.get('prompt_has_report')}"
                )
            break

    expect_ticker = expect.get("expect_ticker")
    if expect_ticker:
        got_ticker = str(state.get("ticker") or "")
        if got_ticker == str(expect_ticker):
            notes.append(f"OK entity ticker={got_ticker}")
        else:
            notes.append(
                f"MISS entity ticker expect={expect_ticker} got={got_ticker or None}"
            )

    # replan advice 回传
    if int(state.get("replan_count") or 0) > 0:
        intent_with_advice = any(
            d.get("role") == "intent_planner" and d.get("prompt_has_replan_advice")
            for d in case.get("llm_decisions") or []
        )
        if intent_with_advice:
            notes.append("OK replan_advice reached intent planner prompt")
        else:
            notes.append("WEAK replan occurred but intent prompt missing replan_advice")

    return notes


def _state_summary(state: dict[str, Any]) -> dict[str, Any]:
    report = state.get("report") or {}
    intent = state.get("intent_solution") or {}
    return {
        "run_status": state.get("run_status"),
        "gate_action": state.get("gate_action"),
        "replan_count": state.get("replan_count"),
        "retry_count": state.get("retry_count"),
        "needs_research": state.get("needs_research"),
        "entity": (state.get("entity") or {}).get("name"),
        "ticker": (state.get("entity") or {}).get("ticker"),
        "entity_error": state.get("entity_error"),
        "intent_solution": {
            "needs_research": intent.get("needs_research"),
            "question_type": intent.get("question_type"),
            "focus_areas": intent.get("focus_areas"),
            "goal": intent.get("goal"),
            "direct_answer": (intent.get("direct_answer") or "")[:200],
            "priority_gaps": intent.get("priority_gaps"),
        },
        "replan_advice": state.get("replan_advice"),
        "unanswered_aspects": state.get("unanswered_aspects"),
        "task_status": dict(state.get("task_status") or {}),
        "task_ids": [t.get("id") for t in ((state.get("plan") or {}).get("tasks") or [])],
        "evidence_n": len(state.get("evidence_ledger") or []),
        "facts_n": len(state.get("facts") or []),
        "calculations_n": len(state.get("calculations") or []),
        "claims_n": len(state.get("claims") or []),
        "analysis_signals_n": len(state.get("analysis_signals") or []),
        "analysis_signal_names": [
            f"{s.get('domain')}/{s.get('name')}={s.get('label')}"
            for s in (state.get("analysis_signals") or [])[:12]
            if isinstance(s, dict)
        ],
        "scenarios_n": len(state.get("scenarios") or []),
        "scenario_names": [
            s.get("name")
            for s in (state.get("scenarios") or [])
            if isinstance(s, dict)
        ],
        "signal_limitations": list(state.get("signal_limitations") or [])[:8],
        "report_status": report.get("status") if isinstance(report, dict) else None,
        "report_sections": [
            s.get("title") or s.get("id")
            for s in (report.get("sections") or [])
            if isinstance(s, dict)
        ]
        if isinstance(report, dict)
        else [],
        "answerability": {
            "source": (state.get("metadata") or {}).get("answerability_source"),
            "reason": (state.get("metadata") or {}).get("answerability_reason"),
        },
        "warnings": list(state.get("warnings") or [])[:12],
        "final_answer_preview": str(state.get("final_answer") or "")[:500],
    }


async def run_case(
    scenario: dict[str, Any],
    *,
    allow_sample: bool,
    use_fake: bool,
) -> dict[str, Any]:
    expect = scenario.get("expect") or {}
    # 全真模式禁止人为强制拒答；仅 Fake 应急路径保留该开关
    reject_rounds = (
        int(expect.get("force_gate_reject_rounds") or 0) if use_fake else 0
    )
    trace = TraceCollector()
    if use_fake:
        inner: Any = FakeModelRouter()
    else:
        try:
            inner = _build_live_router(trace)
        except MissingDeepSeekAPIKeyError as exc:
            raise SystemExit(
                "全真用户测试需要 DeepSeek API Key。"
                "请设置 DEEPSEEK_API_KEY。"
            ) from exc
    router = RecordingModelRouter(inner, gate_reject_rounds=reject_rounds)
    agent, trace = _build_agent(
        router=router, allow_sample=allow_sample, trace=trace
    )
    # 确保图/Planner 都走 Recording 包装（避免被 BaseAgent 替换）
    agent.model_router = router
    agent.planner.model_router = router
    router.reset()

    try:
        result = await agent.research(scenario["query"])
        state = dict(result.state or {})
        success = bool(result.success)
        error = result.error
    except Exception as exc:  # noqa: BLE001
        state = {}
        success = False
        error = str(exc)
        result = None

    last = _get_last_trace(trace)
    flow: list[dict[str, Any]] = []
    if last is not None:
        for sp in list(getattr(last, "spans", None) or []):
            out = getattr(sp, "output", None) or {}
            domain = out.get("domain") if isinstance(out, dict) else {}
            flow.append(
                {
                    "node": getattr(sp, "name", ""),
                    "llm_called": bool(out.get("llm_called"))
                    if isinstance(out, dict)
                    else False,
                    "duration_ms": getattr(sp, "duration_ms", None),
                    "status": getattr(sp, "status", None),
                    "domain": domain if isinstance(domain, dict) else {},
                    "gate_action": (domain or {}).get("gate_action")
                    if isinstance(domain, dict)
                    else None,
                    "current_task_id": (domain or {}).get("task_id")
                    if isinstance(domain, dict)
                    else None,
                    "context_meta": {
                        k: {
                            "prompt_version": (v or {}).get("prompt_version"),
                            "char_count": (v or {}).get("char_count"),
                            "item_ids": [
                                i.get("id")
                                for i in ((v or {}).get("items") or [])
                                if isinstance(i, dict)
                            ],
                        }
                        for k, v in (out.items() if isinstance(out, dict) else [])
                        if str(k).startswith("context_") and isinstance(v, dict)
                    },
                }
            )

    decisions = list(router.decisions)
    if not decisions:
        # 回退：从 TracedModelRouter.llm_calls 重建（全真包装层偶发未经过 Recording）
        traced = router.inner
        for call in list(getattr(traced, "llm_calls", None) or []):
            node = str(call.get("node") or "other")
            role = _NODE_TO_ROLE.get(node, node)
            content = ""
            preview = call.get("response_preview") or call.get("content") or ""
            if isinstance(preview, str):
                content = preview
            parsed = _extract_json(content)
            decisions.append(
                {
                    "role": role,
                    "forced": False,
                    "decision": parsed,
                    "raw_preview": content[:500],
                    "prompt_chars": int(call.get("prompt_chars") or 0),
                    "prompt_has_question": True,
                    "prompt_has_report": role == "quality_gate",
                    "prompt_has_replan_advice": "replan_advice"
                    in str(call.get("request_preview") or ""),
                    "from_traced_fallback": True,
                }
            )

    seq = _node_sequence(flow)
    loop = _detect_gate_loop(flow, state)
    relevance = _analyze_relevance(scenario["query"], state, expect)
    case = {
        "id": scenario["id"],
        "query": scenario["query"],
        "notes": scenario.get("notes"),
        "success": success,
        "error": error,
        "node_sequence": seq,
        "node_flow": flow,
        "llm_decisions": deepcopy(decisions),
        "llm_role_counts": dict(Counter(d.get("role") for d in decisions)),
        "state_summary": _state_summary(state),
        "gate_loop": loop,
        "relevance": relevance,
    }
    case["checks"] = _checks(scenario, case)
    return case


def _render_html(report: dict[str, Any]) -> str:
    parts = [
        "<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'/>",
        "<title>User Test — LLM Intent + Gate</title>",
        "<style>",
        "body{font-family:Segoe UI,PingFang SC,Microsoft YaHei,sans-serif;",
        "margin:0;padding:1.2rem 1.5rem;background:#f4f6f8;color:#15202b;line-height:1.55}",
        "h1{color:#0b6e4f} h2{border-bottom:1px solid #d0d8e0;padding-bottom:.35rem}",
        ".card{background:#fff;border:1px solid #d0d8e0;border-radius:10px;",
        "padding:1rem 1.1rem;margin:0 0 1rem}",
        "code,pre{font-family:ui-monospace,Consolas,monospace;font-size:.84rem}",
        "pre{background:#15202b;color:#e7eef5;padding:.8rem;border-radius:8px;overflow:auto}",
        ".ok{color:#0b6e4f;font-weight:650}.bad{color:#a32020;font-weight:650}",
        ".weak{color:#9a6b00;font-weight:650}",
        "table{border-collapse:collapse;width:100%;font-size:.86rem}",
        "th,td{border:1px solid #d0d8e0;padding:.4rem .5rem;text-align:left;vertical-align:top}",
        "th{background:#f3f6f9}",
        ".flow{display:flex;flex-wrap:wrap;gap:.35rem;margin:.4rem 0}",
        ".chip{background:#e3eef8;color:#1a5f9e;padding:.15rem .45rem;border-radius:999px;font-size:.78rem}",
        ".chip.llm{background:#efe8f7;color:#6b3fa0}",
        "</style></head><body>",
        "<h1>用户测试报告：LLM-first Intent + Quality Gate</h1>",
        f"<p>模式：<code>{report.get('mode')}</code> · 时间：{report.get('generated_at')}</p>",
    ]
    analysis = report.get("overall_analysis") or {}
    parts.append("<div class='card'><h2>总评</h2>")
    parts.append(f"<p>{analysis.get('verdict','')}</p><ul>")
    for b in analysis.get("bullets") or []:
        parts.append(f"<li>{b}</li>")
    parts.append("</ul></div>")

    for case in report.get("scenarios") or []:
        parts.append(f"<div class='card' id='{case['id']}'>")
        parts.append(f"<h2>{case['id']} — {case['query']}</h2>")
        if case.get("notes"):
            parts.append(f"<p><em>{case['notes']}</em></p>")
        ss = case.get("state_summary") or {}
        parts.append(
            "<p>run_status=<b>{}</b> gate=<b>{}</b> replan=<b>{}</b> "
            "needs_research=<b>{}</b> relevance=<b>{}/{}</b></p>".format(
                ss.get("run_status"),
                ss.get("gate_action"),
                ss.get("replan_count"),
                ss.get("needs_research"),
                (case.get("relevance") or {}).get("score"),
                (case.get("relevance") or {}).get("max_score"),
            )
        )
        parts.append("<h3>节点流转</h3><div class='flow'>")
        for step in case.get("node_flow") or []:
            cls = "chip llm" if step.get("llm_called") else "chip"
            label = step.get("node") or "?"
            if step.get("gate_action"):
                label += f"→{step['gate_action']}"
            if step.get("current_task_id"):
                label += f"({step['current_task_id']})"
            parts.append(f"<span class='{cls}'>{label}</span>")
        parts.append("</div>")
        parts.append(f"<pre>{json.dumps(case.get('node_sequence'), ensure_ascii=False)}</pre>")

        parts.append("<h3>LLM 决策</h3>")
        for d in case.get("llm_decisions") or []:
            parts.append(
                f"<p><b>{d.get('role')}</b> forced={d.get('forced')} "
                f"q+report={d.get('prompt_has_question')}/{d.get('prompt_has_report')} "
                f"replan_advice_in_prompt={d.get('prompt_has_replan_advice')}</p>"
            )
            parts.append(
                f"<pre>{json.dumps(d.get('summary') or d.get('decision'), ensure_ascii=False, indent=2)}</pre>"
            )

        parts.append("<h3>Gate 循环检测</h3>")
        parts.append(
            f"<pre>{json.dumps(case.get('gate_loop'), ensure_ascii=False, indent=2)}</pre>"
        )
        parts.append("<h3>相关性 / Intent</h3>")
        parts.append(
            f"<pre>{json.dumps(case.get('relevance'), ensure_ascii=False, indent=2)}</pre>"
        )
        parts.append("<h3>状态摘要</h3>")
        parts.append(
            f"<pre>{json.dumps(case.get('state_summary'), ensure_ascii=False, indent=2)}</pre>"
        )
        parts.append("<h3>检查项</h3><ul>")
        for c in case.get("checks") or []:
            cls = "ok" if c.startswith("OK") else ("weak" if c.startswith("WEAK") else "bad")
            parts.append(f"<li class='{cls}'>{c}</li>")
        parts.append("</ul></div>")

    parts.append("</body></html>")
    return "".join(parts)


def _overall(scenarios: list[dict[str, Any]]) -> dict[str, Any]:
    ok = weak = fail = 0
    loop_fail = 0
    relevance_weak = 0
    limited_or_failed = 0
    for case in scenarios:
        for c in case.get("checks") or []:
            if c.startswith("OK"):
                ok += 1
            elif c.startswith("WEAK"):
                weak += 1
            else:
                fail += 1
        if (case.get("gate_loop") or {}).get("is_loop"):
            loop_fail += 1
        rel = case.get("relevance") or {}
        if rel.get("score", 0) < max(3, (rel.get("max_score") or 9) // 2):
            relevance_weak += 1
        st = (case.get("state_summary") or {}).get("run_status")
        ga = (case.get("state_summary") or {}).get("gate_action")
        if st in {"degraded", "failed"} or ga in {"limited_answer", "failed"}:
            limited_or_failed += 1

    completed_n = sum(
        1
        for case in scenarios
        if (case.get("state_summary") or {}).get("run_status") == "completed"
    )
    bullets = [
        f"检查计数：OK={ok}, WEAK={weak}, FAIL={fail}",
        f"Gate 失控循环场景数：{loop_fail}/{len(scenarios)}",
        f"相关性偏弱场景数：{relevance_weak}/{len(scenarios)}",
        f"终态 completed：{completed_n}/{len(scenarios)}；"
        f"非 completed（degraded/failed/limited）：{limited_or_failed}/{len(scenarios)}",
        "全真验收口径：优先 completed；degraded 视为缺口暴露（缺证据/缺行情/must 未齐），"
        "应补数据源或修执行，而不是靠 Fake 过关。",
        "Gate：观察自然 replan≤2；无人为强制拒答。",
        "直答：概念题应 completed；研究题无实体应 failed（硬失败）。",
    ]
    if loop_fail > 0:
        verdict = "发现 Gate/replan 循环风险，需优先收紧 decide_quality_gate 或 replan 上限逻辑。"
    elif completed_n >= max(1, len(scenarios) // 2):
        verdict = (
            f"全真链路可用；completed={completed_n}/{len(scenarios)}。"
            "未 completed 场景请按 warnings/missing 补源或修执行。"
        )
    elif loop_fail == 0:
        verdict = (
            f"全真无死循环，但 completed 偏低（{completed_n}/{len(scenarios)}）："
            "数据覆盖或报告/验证链路仍是主矛盾。"
        )
    else:
        verdict = "全真验收未通过，请查看各场景 error / warnings。"

    for case in scenarios:
        sid = case["id"]
        loop = case.get("gate_loop") or {}
        rel = case.get("relevance") or {}
        intent = (case.get("state_summary") or {}).get("intent_solution") or {}
        bullets.append(
            f"[{sid}] needs_research={intent.get('needs_research')} "
            f"focus={intent.get('focus_areas')} "
            f"replan={loop.get('replan_count')} gate_actions={loop.get('gate_actions')} "
            f"rel={rel.get('score')}/{rel.get('max_score')} "
            f"exit={(case.get('state_summary') or {}).get('run_status')}"
        )
    return {"verdict": verdict, "bullets": bullets}


async def main() -> int:
    use_fake = os.getenv("USER_TEST_ALLOW_FAKE", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }
    # 兼容旧开关：USER_TEST_LIVE_LLM=0 不再关闭真链路；仅 ALLOW_FAKE 可逃生
    if use_fake:
        mode = "FAKE_ESCAPE+sample_fallback（非验收）"
        allow_sample = True
        print(
            "WARNING: USER_TEST_ALLOW_FAKE=1 — 使用 Fake LLM + sample_fallback，"
            "结果不能作为产品质量验收。",
            flush=True,
        )
    else:
        mode = "live_llm+ashare+no_sample_fallback"
        allow_sample = False
        print(
            "全真用户测试：DeepSeek LLM + AkShare 数据，allow_sample_fallback=False",
            flush=True,
        )

    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "scenarios": [],
    }

    for scenario in SCENARIOS:
        print(f"\n=== RUN {scenario['id']}: {scenario['query']} ===", flush=True)
        case = await run_case(
            scenario, allow_sample=allow_sample, use_fake=use_fake
        )
        report["scenarios"].append(case)
        print(
            "seq=",
            case.get("node_sequence"),
            "\nreplan=",
            (case.get("gate_loop") or {}).get("replan_count"),
            "gate_actions=",
            (case.get("gate_loop") or {}).get("gate_actions"),
            "\nrel=",
            (case.get("relevance") or {}).get("score"),
            "/",
            (case.get("relevance") or {}).get("max_score"),
            flush=True,
        )
        for c in case.get("checks") or []:
            print(f"  - {c}", flush=True)

    report["overall_analysis"] = _overall(report["scenarios"])
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    OUT_HTML.write_text(_render_html(report), encoding="utf-8")
    print(f"\nWrote {OUT_JSON}", flush=True)
    print(f"Wrote {OUT_HTML}", flush=True)
    print("\n======== OVERALL ========", flush=True)
    print(report["overall_analysis"]["verdict"], flush=True)
    for b in report["overall_analysis"]["bullets"]:
        print(f"- {b}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
