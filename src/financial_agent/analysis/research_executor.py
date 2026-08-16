"""Research Executor：检索年报公告并产出 Evidence/Claim。"""

from __future__ import annotations

from uuid import uuid4

from agent_base.agent_core.context import RunContext
from agent_base.tools.executor import ToolExecutor
from agent_base.tracing import TraceCollector

from financial_agent.evidence.schemas import (
    Claim,
    Evidence,
    PeerComparisonMatrix,
    ResearchTask,
    TaskResult,
)


class ResearchExecutor:
    def __init__(
        self,
        tool_executor: ToolExecutor,
        *,
        trace_collector: TraceCollector | None = None,
    ) -> None:
        self.tool_executor = tool_executor
        self.trace = trace_collector

    async def execute(
        self,
        task: ResearchTask,
        *,
        ctx: RunContext,
        entity: str,
        ticker: str | None = None,
        period: str | None = None,
        search_query: str | None = None,
    ) -> TaskResult:
        if search_query:
            query = search_query.strip()
        else:
            from financial_agent.planner.intent import build_search_query

            topic = (task.retrieval_filters or {}).get("topic")
            focus = [str(topic)] if topic else None
            query = build_search_query(
                entity=entity,
                user_query=task.goal or entity,
                task_goal=task.goal or "",
                focus_areas=focus,
            )
        filters = dict(task.retrieval_filters or {"company": entity})
        filters.setdefault("company", entity)
        if ticker:
            filters["ticker"] = ticker
        if period:
            filters.setdefault("period", period)
        args = {
            "query": query,
            "top_k": 8,
            "filters": filters,
        }
        if self.trace is not None:
            with self.trace.span(
                "tool:financial_retrieval",
                input={
                    "tool": "financial_retrieval",
                    "query": query,
                    "filters": args["filters"],
                },
            ) as span:
                result = await self.tool_executor.execute(
                    "financial_retrieval", args, ctx
                )
                raw_evidence = (result.output or {}).get("evidence") or []
                span.output = {
                    "success": result.success,
                    "retrieval_count": len(raw_evidence),
                    "evidence_ids": [
                        e.get("id") for e in raw_evidence if isinstance(e, dict)
                    ],
                }
        else:
            result = await self.tool_executor.execute("financial_retrieval", args, ctx)

        if not result.success:
            return TaskResult(task_id=task.id, success=False, error=result.error)

        raw_evidence = (result.output or {}).get("evidence") or []
        evidence = [Evidence.model_validate(item) for item in raw_evidence]
        claims: list[Claim] = []
        for item in evidence[:3]:
            claims.append(
                Claim(
                    id=f"claim_{uuid4().hex[:10]}",
                    text=f"来源《{item.document}》支持：{item.content[:120]}",
                    evidence_ids=[item.id],
                    confidence=0.7,
                    claim_type="text",
                )
            )
        peer_matrices: list[PeerComparisonMatrix] = []
        seen_matrix_ids: set[str] = set()
        for item in evidence:
            raw_matrix = (item.metadata or {}).get("peer_matrix")
            if not isinstance(raw_matrix, dict):
                continue
            try:
                matrix = PeerComparisonMatrix.model_validate(raw_matrix)
            except Exception:  # noqa: BLE001
                continue
            if matrix.id in seen_matrix_ids:
                continue
            seen_matrix_ids.add(matrix.id)
            peer_matrices.append(matrix)
        success = bool(evidence)
        warnings: list[str] = []
        error: str | None = None if success else "未检索到相关证据"
        # 定性能力：有证据但无一满足主题实质 → 不记成功（避免空转 succeeded）
        cap = str(task.capability_id or "")
        topic = str((task.retrieval_filters or {}).get("topic") or "").lower()
        qualitative = cap == "qualitative_topic_research" or topic in {
            "risk",
            "competition",
            "business_quality",
            "disclosure",
        }
        if success and qualitative:
            from financial_agent.research.procedure.topic_coverage import (
                evidence_covers_topics,
                topics_for_step,
            )

            topics = topics_for_step(
                step_id=str(task.procedure_step_id or topic or task.id),
                input_requirements=[topic] if topic else [],
                capability_id=cap,
            )
            if topics and not evidence_covers_topics(evidence, topics):
                success = False
                error = "qualitative_topic_uncovered"
                warnings.append("error_code:qualitative_topic_uncovered")
        if not success and not warnings:
            warnings.append("retrieval_empty")
        return TaskResult(
            task_id=task.id,
            success=success,
            evidence=evidence,
            claims=claims,
            peer_matrices=peer_matrices,
            error=error,
            warnings=warnings,
        )
