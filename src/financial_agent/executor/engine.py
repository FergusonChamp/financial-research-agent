"""Bounded Execution Engine。"""

from __future__ import annotations

from agent_base.agent_core.context import RunContext

from financial_agent.analysis.analysis_executor import AnalysisExecutor
from financial_agent.analysis.financial_executor import FinancialExecutor
from financial_agent.analysis.research_executor import ResearchExecutor
from financial_agent.analysis.valuation_executor import ValuationExecutor
from financial_agent.evidence.schemas import (
    Claim,
    Evidence,
    ResearchPlan,
    ResearchTask,
    TaskResult,
    TaskStatus,
)
from financial_agent.executor.policy import DEFAULT_MAX_TASK_RETRIES, DEFAULT_TOOL_WHITELIST
from financial_agent.executor.router import route_task_type


class BoundedExecutionEngine:
    def __init__(
        self,
        *,
        research: ResearchExecutor,
        financial: FinancialExecutor,
        valuation: ValuationExecutor,
        analysis: AnalysisExecutor | None = None,
        max_task_retries: int = DEFAULT_MAX_TASK_RETRIES,
        tool_whitelist: set[str] | frozenset[str] | None = None,
    ) -> None:
        self.research = research
        self.financial = financial
        self.valuation = valuation
        self.analysis = analysis or AnalysisExecutor()
        self.max_task_retries = max_task_retries
        self.tool_whitelist = set(tool_whitelist or DEFAULT_TOOL_WHITELIST)

    def ready_tasks(
        self,
        plan: ResearchPlan,
        task_status: dict[str, str],
    ) -> list[ResearchTask]:
        done = {
            tid
            for tid, status in task_status.items()
            if status == TaskStatus.SUCCEEDED.value
        }
        blocked = {
            tid
            for tid, status in task_status.items()
            if status
            in {
                TaskStatus.FAILED.value,
                TaskStatus.SKIPPED.value,
                TaskStatus.BLOCKED.value,
            }
        }
        ready: list[ResearchTask] = []
        for task in plan.tasks:
            status = task_status.get(task.id, TaskStatus.PENDING.value)
            if status in {
                TaskStatus.SUCCEEDED.value,
                TaskStatus.RUNNING.value,
                TaskStatus.SKIPPED.value,
                TaskStatus.FAILED.value,
                TaskStatus.BLOCKED.value,
            }:
                continue
            if any(dep in blocked for dep in task.depends):
                continue
            if all(dep in done for dep in task.depends):
                ready.append(task)
        order = {tid: i for i, tid in enumerate(plan.execution_order)}
        ready.sort(key=lambda t: order.get(t.id, 999))
        return ready

    def _check_tools(self, task: ResearchTask) -> str | None:
        missing = [t for t in task.required_tools if t not in self.tool_whitelist]
        if missing:
            return f"任务 {task.id} 所需工具不在白名单: {missing}"
        return None

    async def execute_task(
        self,
        task: ResearchTask,
        *,
        ctx: RunContext,
        entity: str,
        ticker: str | None,
        period: str | None,
        evidence_ids: list[str],
        evidence: list[Evidence] | None = None,
        claims: list[Claim] | None = None,
        search_query: str | None = None,
    ) -> TaskResult:
        tool_err = self._check_tools(task)
        if tool_err:
            return TaskResult(task_id=task.id, success=False, error=tool_err)

        route = route_task_type(task.type)
        attempts = 0
        last: TaskResult | None = None
        while attempts <= self.max_task_retries:
            attempts += 1
            if route == "research":
                last = await self.research.execute(
                    task,
                    ctx=ctx,
                    entity=entity,
                    ticker=ticker,
                    period=period,
                    search_query=search_query,
                )
            elif route == "financial":
                last = await self.financial.execute(
                    task,
                    ctx=ctx,
                    entity=entity,
                    ticker=ticker,
                    evidence_ids=evidence_ids,
                    evidence=evidence,
                )
            elif route == "analysis":
                last = await self.analysis.execute(
                    task,
                    ctx=ctx,
                    entity=entity,
                    ticker=ticker,
                    evidence_ids=evidence_ids,
                    evidence=evidence,
                    claims=claims,
                )
            else:
                last = await self.valuation.execute(
                    task,
                    ctx=ctx,
                    entity=entity,
                    ticker=ticker,
                    evidence_ids=evidence_ids,
                    evidence=evidence,
                )
            if last.success:
                return last
        assert last is not None
        return last
