"""失败语义：entity fail 则 skipped；空 Evidence 则 degraded + gate failed。"""

from __future__ import annotations

import pytest
from agent_base.agent_core.config import AgentConfig
from agent_base.agent_core.context import RunContext
from agent_base.agent_core.metadata import AgentMetadata
from agent_base.tools.base import BaseTool, ToolResult
from agent_base.tools.executor import ToolExecutor
from agent_base.tools.registry import ToolRegistry
from agent_base.tracing import TraceCollector

from financial_agent.agent.financial_agent import FinancialResearchAgent
from financial_agent.agent.report import generate_report
from financial_agent.evidence.schemas import ResearchPlan, ResearchTask, TaskType
from financial_agent.executor.policy import DEFAULT_TOOL_WHITELIST
from financial_agent.planner.planner import StructuredPlanner
from financial_agent.verification.citation import verify_claims
from financial_agent.verification.quality_gate import decide_quality_gate
from research_api.services.state_projector import project_snapshot
from research_api.services.trace_projector import project_graph_and_timeline


class _FailResolver(BaseTool):
    name = "company_resolver"
    description = "stub fail"
    permission = "*"

    def schema(self):
        return {"type": "object", "properties": {"query": {"type": "string"}}}

    async def ainvoke(self, args, ctx):
        return ToolResult(success=False, error="entity_not_found:不存在的公司XYZ")


class _EmptyRetrieval(BaseTool):
    name = "financial_retrieval"
    description = "stub empty"
    permission = "*"

    def schema(self):
        return {"type": "object", "properties": {"query": {"type": "string"}}}

    async def ainvoke(self, args, ctx):
        return ToolResult(success=True, output={"evidence": []})


class _OkResolver(BaseTool):
    name = "company_resolver"
    description = "stub ok"
    permission = "*"

    def schema(self):
        return {"type": "object", "properties": {"query": {"type": "string"}}}

    async def ainvoke(self, args, ctx):
        return ToolResult(
            success=True,
            output={
                "entity": {
                    "name": "测试股份",
                    "ticker": "600000",
                    "industry": None,
                    "aliases": [],
                },
                "period": {"start": "2021", "end": "2024", "label": "2021-2024"},
            },
        )


class _NoopCalc(BaseTool):
    name = "financial_calculator"
    description = "noop"
    permission = "*"

    def schema(self):
        return {"type": "object", "properties": {}}

    async def ainvoke(self, args, ctx):
        return ToolResult(success=False, error="noop")


class _NoopData(BaseTool):
    name = "financial_data"
    description = "noop"
    permission = "*"

    def schema(self):
        return {"type": "object", "properties": {}}

    async def ainvoke(self, args, ctx):
        return ToolResult(success=False, error="noop")


def _agent(registry: ToolRegistry) -> FinancialResearchAgent:
    ctx = RunContext(
        tenant_id="local",
        user_id="tester",
        session_id="s-fail",
        permissions=["*"],
    )
    whitelist = set(DEFAULT_TOOL_WHITELIST)
    return FinancialResearchAgent(
        AgentMetadata(id="fin", name="fin", version="0.1.0"),
        AgentConfig(model_alias="chat.default"),
        tool_executor=ToolExecutor(registry),
        run_context=ctx,
        planner=StructuredPlanner(model_router=None, tool_whitelist=whitelist),
        model_router=None,
        trace_collector=TraceCollector(),
        tool_whitelist=whitelist,
        allow_sample_fallback=False,
    )


@pytest.mark.asyncio
async def test_entity_not_found_skips_downstream():
    registry = ToolRegistry()
    registry.register(_FailResolver())
    registry.register(_EmptyRetrieval())
    registry.register(_NoopCalc())
    registry.register(_NoopData())
    agent = _agent(registry)
    result = await agent.research("分析不存在的公司XYZ未来投资价值")
    state = result.state
    assert state.get("entity_error")
    assert state.get("run_status") == "failed"
    domain = state.get("node_domain_status") or {}
    assert domain.get("resolve_entity") == "failed"
    assert domain.get("planning") == "skipped"
    report = state.get("report") or {}
    assert report.get("status") == "degraded"
    assert (state.get("verification") or {}).get("passed") is False
    assert state.get("gate_action") == "failed"
    # 投影：后续不再 done
    snap = project_snapshot(
        research_id="r1",
        query="q",
        status="failed",
        status_message="failed",
        state=state,
    )
    by_id = {n["id"]: n["status"] for n in snap["graph"]["nodes"]}
    assert by_id["resolve_entity"] == "failed"
    assert by_id["planning"] == "skipped"
    assert by_id["retrieval"] == "skipped"
    assert by_id["financial_analysis"] == "skipped"
    # 无估值任务时不展示误导性的 Valuation skipped
    assert "valuation" not in by_id or by_id["valuation"] == "skipped"
    assert by_id["report"] == "degraded"
    # 实体失败：verification/quality_gate 标 skipped，避免整图血崩
    assert by_id["verification"] == "skipped"
    assert by_id["quality_gate"] == "skipped"
    assert snap["summary"]["confidence"] == 0.0


@pytest.mark.asyncio
async def test_empty_retrieval_marks_dependents_skipped():
    registry = ToolRegistry()
    registry.register(_OkResolver())
    registry.register(_EmptyRetrieval())
    registry.register(_NoopCalc())
    registry.register(_NoopData())
    agent = _agent(registry)
    result = await agent.research("分析测试股份 2021-2024 投资价值")
    state = result.state
    assert not state.get("evidence_ledger")
    task_status = state.get("task_status") or {}
    assert any(v == "failed" for v in task_status.values())
    assert any(v == "skipped" for v in task_status.values())
    report = state.get("report") or {}
    assert report.get("status") == "degraded"
    assert report.get("confidence") == 0.0
    assert state.get("run_status") == "degraded"
    assert state.get("gate_action") == "failed"
    domain = state.get("node_domain_status") or {}
    assert domain.get("retrieval") == "failed"
    assert domain.get("financial_analysis") == "skipped"
    assert domain.get("valuation") == "skipped"
    assert domain.get("quality_gate") == "failed"


def test_quality_gate_force_fail_on_empty_evidence():
    from financial_agent.evidence.schemas import VerificationResult

    decision = decide_quality_gate(
        VerificationResult(passed=True, issues=[]),
        retry_count=0,
        max_retries=2,
        force_fail=True,
    )
    assert decision.action == "failed"


def test_report_confidence_zero_without_evidence():
    plan = ResearchPlan(
        entity="X",
        period="2021-2024",
        tasks=[
            ResearchTask(
                id="financial_report",
                type=TaskType.RETRIEVAL,
                goal="retrieve",
            )
        ],
    )
    report = generate_report(
        plan=plan,
        claims=[],
        evidence=[],
        calculations=[],
        task_status={"financial_report": "failed", "financial_metrics": "skipped"},
    )
    assert report.status == "degraded"
    assert report.confidence == 0.0
    result = verify_claims([], [], [], task_status={"financial_report": "failed"})
    assert result.passed is False
    assert any(i.code == "no_evidence" for i in result.issues)


def test_projector_does_not_mark_pending_done_on_completed():
    state = {
        "run_status": "completed",
        "entity": {"name": "贵州茅台", "ticker": "600519"},
        "plan": {
            "entity": "贵州茅台",
            "tasks": [
                {
                    "id": "financial_report",
                    "type": "retrieval",
                    "goal": "r",
                    "depends": [],
                },
                {
                    "id": "financial_metrics",
                    "type": "financial_analysis",
                    "goal": "f",
                    "depends": ["financial_report"],
                },
            ],
        },
        "task_status": {
            "financial_report": "failed",
            "financial_metrics": "skipped",
        },
        "node_domain_status": {
            "resolve_entity": "done",
            "planning": "done",
            "retrieval": "failed",
            "financial_analysis": "skipped",
            "valuation": "skipped",
            "report": "degraded",
            "verification": "failed",
            "quality_gate": "failed",
        },
        "evidence_ledger": [],
        "calculations": [],
        "claims": [],
        "report": {
            "title": "d",
            "entity": "贵州茅台",
            "executive_summary": "no data",
            "sections": [],
            "status": "degraded",
            "degradation_reasons": ["no_evidence"],
            "confidence": 0.0,
        },
        "verification": {"passed": False, "issues": [{"code": "no_evidence"}]},
        "gate_action": "failed",
        "run_status": "degraded",
    }
    snap = project_snapshot(
        research_id="r",
        query="q",
        status="degraded",
        status_message="degraded",
        state=state,
    )
    by_id = {n["id"]: n["status"] for n in snap["graph"]["nodes"]}
    assert by_id["retrieval"] == "failed"
    assert by_id["financial_analysis"] == "skipped"
    assert "valuation" not in by_id  # 计划无估值任务，不展示 skipped 估值阶段
    assert by_id["report"] == "degraded"
    assert snap["status"] == "degraded"
    assert snap["summary"]["confidence"] == 0.0


def test_trace_maps_execute_task_by_type():
    state = {
        "plan": {
            "tasks": [
                {"id": "t_ret", "type": "retrieval", "goal": "r"},
                {"id": "t_fin", "type": "financial_analysis", "goal": "f"},
                {"id": "t_val", "type": "valuation", "goal": "v"},
            ]
        },
        "task_status": {
            "t_ret": "succeeded",
            "t_fin": "succeeded",
            "t_val": "failed",
        },
        "node_domain_status": {
            "resolve_entity": "done",
            "planning": "done",
            "retrieval": "done",
            "financial_analysis": "done",
            "valuation": "failed",
            "report": "degraded",
            "verification": "failed",
            "quality_gate": "failed",
        },
        "evidence_ledger": [{"id": "e1"}],
        "report": {"status": "degraded"},
        "verification": {"passed": False},
        "gate_action": "failed",
    }
    curated = project_graph_and_timeline(
        state=state,
        trace_record={
            "trace_id": "tr1",
            "query": "q",
            "status": "ok",
            "created_at": "2026-01-01T00:00:00+00:00",
            "spans": [
                {
                    "span_id": "s1",
                    "name": "execute_task",
                    "start_time": "2026-01-01T00:00:01+00:00",
                    "end_time": "2026-01-01T00:00:02+00:00",
                    "duration_ms": 1000,
                    "status": "ok",
                    "input": {},
                    "output": {"current_task_id": "t_fin"},
                    "metadata": {},
                }
            ],
            "metadata": {},
        },
        run_status="degraded",
    )
    by_id = {n["id"]: n["status"] for n in curated["graph"]["nodes"]}
    assert by_id["financial_analysis"] == "done"
    assert by_id["valuation"] == "failed"
    assert by_id["report"] == "degraded"
    assert curated["timeline"]
    assert curated["node_details"].get("financial_analysis")
