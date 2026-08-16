"""增强后 Agent 用户场景验收脚本（默认全真链路）。

观察点：
- ResearchProcedure / methods 展开
- procedure_completion / step_methods
- gap / critical_incomplete
- 报告是否按 procedure step 分节

默认：DeepSeek LLM + AkShare，allow_sample_fallback=False。
应急离线：USER_TEST_ALLOW_FAKE=1。
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_base.agent_core.config import AgentConfig
from agent_base.agent_core.context import RunContext
from agent_base.agent_core.metadata import AgentMetadata
from agent_base.tools.executor import ToolExecutor
from agent_base.tracing import TraceCollector

from financial_agent.agent.financial_agent import FinancialResearchAgent
from financial_agent.executor.policy import DEFAULT_TOOL_WHITELIST
from financial_agent.llm import MissingDeepSeekAPIKeyError, build_deepseek_router
from financial_agent.llm.fake_router import FakeModelRouter
from financial_agent.planner.planner import StructuredPlanner
from financial_agent.retrieval.rag_integration import build_default_retriever
from financial_agent.tools import build_tool_registry


SCENARIOS = [
    {
        "id": "investment",
        "query": "分析贵州茅台未来投资价值",
        "expect_steps": [
            "historical_growth",
            "profitability",
            "valuation",
            "risk_analysis",
        ],
        "expect_methods": {"profitability": ["metric_collection", "margin_analysis"]},
    },
    {
        "id": "profitability",
        "query": "分析贵州茅台盈利能力",
        "expect_steps": ["profitability"],
        "expect_methods": {"profitability": ["metric_collection", "margin_analysis"]},
    },
    {
        "id": "peer",
        "query": "比较贵州茅台和五粮液盈利能力",
        "expect_steps": ["financial_metrics_matrix", "profitability_comparison"],
        "expect_methods": {},
    },
    {
        "id": "unsupported",
        "query": "分析贵州茅台市场份额",
        "expect_steps": [],
        "expect_methods": {},
        "expect_limited_or_blocked": True,
    },
]


def _build_agent(*, allow_sample: bool, use_fake: bool) -> FinancialResearchAgent:
    ctx = RunContext(
        tenant_id="user-test",
        user_id="tester",
        session_id="user-test-session",
        permissions=["*"],
    )
    retriever = build_default_retriever()
    registry = build_tool_registry(retriever=retriever)
    executor = ToolExecutor(registry)
    trace = TraceCollector()
    if use_fake:
        router: Any = FakeModelRouter()
    else:
        try:
            router = build_deepseek_router(
                models_yaml=ROOT / "configs" / "models.yaml",
                trace=trace,
            )
        except MissingDeepSeekAPIKeyError as exc:
            raise SystemExit(
                "全真用户测试需要 DeepSeek API Key。"
                "请设置 DEEPSEEK_API_KEY。"
            ) from exc
    whitelist = set(DEFAULT_TOOL_WHITELIST)
    planner = StructuredPlanner(model_router=router, tool_whitelist=whitelist)
    return FinancialResearchAgent(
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


def _summarize(state: dict[str, Any]) -> dict[str, Any]:
    meta = state.get("metadata") or {}
    proc = state.get("research_procedure") or {}
    plan = state.get("plan") or {}
    tasks = plan.get("tasks") or []
    report = state.get("report") or {}
    sections = report.get("sections") or []
    completion = meta.get("procedure_completion") or {}
    return {
        "run_status": state.get("run_status"),
        "gate_action": meta.get("gate_action") or state.get("gate_action"),
        "entity": (state.get("entity") or {}).get("name"),
        "ticker": (state.get("entity") or {}).get("ticker"),
        "question_type": proc.get("question_type"),
        "procedure_steps": [s.get("id") for s in (proc.get("steps") or [])],
        "step_methods": {
            s.get("id"): s.get("research_methods")
            for s in (proc.get("steps") or [])
            if s.get("research_methods")
        },
        "task_ids": [t.get("id") for t in tasks],
        "task_methods": {
            t.get("id"): {
                "method": t.get("method"),
                "capability_id": t.get("capability_id"),
                "procedure_step_id": t.get("procedure_step_id"),
            }
            for t in tasks
            if t.get("procedure_step_id")
        },
        "task_status": dict(state.get("task_status") or {}),
        "procedure_completion": completion.get("procedure_completion") or {},
        "step_methods_status": completion.get("step_methods") or {},
        "critical_incomplete": completion.get("critical_incomplete"),
        "missing_requirements": completion.get("missing_requirements") or [],
        "evidence_n": len(state.get("evidence_ledger") or []),
        "facts_n": len(state.get("facts") or []),
        "calculations_n": len(state.get("calculations") or []),
        "claims_n": len(state.get("claims") or []),
        "report_section_ids": [s.get("id") for s in sections],
        "report_status": report.get("status"),
        "final_answer_preview": str(state.get("final_answer") or "")[:400],
        "warnings": list(state.get("warnings") or [])[:8],
    }


def _evaluate(scenario: dict[str, Any], summary: dict[str, Any]) -> list[str]:
    notes: list[str] = []
    steps = set(summary.get("procedure_steps") or [])
    for sid in scenario.get("expect_steps") or []:
        if sid in steps:
            notes.append(f"OK step present: {sid}")
        else:
            notes.append(f"MISS step: {sid}")
    for sid, methods in (scenario.get("expect_methods") or {}).items():
        got = set((summary.get("step_methods") or {}).get(sid) or [])
        for m in methods:
            if m in got:
                notes.append(f"OK method on {sid}: {m}")
            else:
                notes.append(f"MISS method on {sid}: {m}")
        # multi-method expansion
        method_tasks = [
            tid
            for tid, info in (summary.get("task_methods") or {}).items()
            if info.get("procedure_step_id") == sid and info.get("method") in methods
        ]
        if len(methods) >= 2:
            if len(method_tasks) >= 2:
                notes.append(f"OK multi-method tasks for {sid}: {method_tasks}")
            else:
                notes.append(f"WEAK multi-method expansion for {sid}: {method_tasks}")
    section_ids = set(summary.get("report_section_ids") or [])
    if scenario["id"] == "investment":
        for sid in ("profitability", "valuation", "historical_growth"):
            if sid in section_ids:
                notes.append(f"OK report section: {sid}")
            else:
                notes.append(f"MISS report section: {sid}")
    if scenario.get("expect_limited_or_blocked"):
        gate = str(summary.get("gate_action") or "")
        run = str(summary.get("run_status") or "")
        blocked = any(
            st in {"blocked", "unsupported"}
            for st in (summary.get("procedure_completion") or {}).values()
        ) or any(
            (info or {}).get("method") == "blocked_no_capability"
            for info in (summary.get("task_methods") or {}).values()
        )
        if gate in {"limited_answer", "failed"} or run in {"degraded", "limited"} or blocked:
            notes.append(f"OK unsupported/limited path gate={gate} run={run}")
        else:
            notes.append(f"WEAK unsupported handling gate={gate} run={run}")
    return notes


async def run_scenario(agent: FinancialResearchAgent, scenario: dict[str, Any]) -> dict[str, Any]:
    result = await agent.research(scenario["query"])
    state = dict(result.state or {})
    summary = _summarize(state)
    summary["success"] = bool(result.success)
    summary["error"] = result.error
    summary["checks"] = _evaluate(scenario, summary)
    return summary


async def main() -> int:
    use_fake = os.getenv("USER_TEST_ALLOW_FAKE", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }
    if use_fake:
        print(
            "WARNING: USER_TEST_ALLOW_FAKE=1 — Fake LLM，不能作为验收。",
            flush=True,
        )
        agent = _build_agent(allow_sample=True, use_fake=True)
        mode = "FAKE_ESCAPE+sample_fallback"
    else:
        print(
            "全真用户测试：DeepSeek LLM + AkShare，allow_sample_fallback=False",
            flush=True,
        )
        agent = _build_agent(allow_sample=False, use_fake=False)
        mode = "live_llm+ashare+no_sample_fallback"
    report: dict[str, Any] = {"mode": mode, "scenarios": {}}
    for scenario in SCENARIOS:
        print(f"\n=== RUN {scenario['id']}: {scenario['query']} ===", flush=True)
        try:
            summary = await run_scenario(agent, scenario)
        except Exception as exc:  # noqa: BLE001
            summary = {"success": False, "error": str(exc), "checks": [f"EXCEPTION:{exc}"]}
        report["scenarios"][scenario["id"]] = summary
        print(json.dumps(summary, ensure_ascii=False, indent=2)[:2500], flush=True)

    out = ROOT / "scripts" / "user_test_enhanced_agent_report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nWrote {out}", flush=True)

    # 汇总
    print("\n======== SUMMARY ========", flush=True)
    for sid, summary in report["scenarios"].items():
        checks = summary.get("checks") or []
        ok = sum(1 for c in checks if c.startswith("OK"))
        miss = sum(1 for c in checks if c.startswith("MISS") or c.startswith("WEAK"))
        print(
            f"{sid}: success={summary.get('success')} "
            f"qtype={summary.get('question_type')} "
            f"sections={summary.get('report_section_ids')} "
            f"checks OK={ok} MISS/WEAK={miss}",
            flush=True,
        )
        for c in checks:
            print(f"  - {c}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
