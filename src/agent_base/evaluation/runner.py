"""EvaluationRunner：对 Traceable agent runner 批量跑评测。"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from agent_base.evaluation.dataset import EvaluationDataset
from agent_base.evaluation.metrics import evaluate_trace
from agent_base.evaluation.report import (
    CaseEvaluationResult,
    MetricEvaluationReport,
)
from agent_base.tracing.models import TraceRecord


@runtime_checkable
class TraceableRunner(Protocol):
    """需提供 run(query) 与 last_trace。"""

    last_trace: TraceRecord | None

    async def run(self, query: str) -> str: ...


class EvaluationRunner:
    """遍历 dataset，经 agent runner 收集 Trace 并打分。"""

    def __init__(
        self,
        dataset: EvaluationDataset,
        agent_runner: TraceableRunner,
        *,
        k: int = 5,
    ) -> None:
        self.dataset = dataset
        self.agent_runner = agent_runner
        self.k = k

    async def evaluate(self) -> MetricEvaluationReport:
        results: list[CaseEvaluationResult] = []
        for case in self.dataset.cases:
            try:
                await self.agent_runner.run(case.question)
                trace = self.agent_runner.last_trace
                if trace is None:
                    results.append(
                        CaseEvaluationResult(
                            case_id=case.id,
                            metrics={},
                            trace_id=None,
                            error="missing last_trace（请开启 RAG_TRACE / TraceCollector）",
                        )
                    )
                    continue
                metrics = evaluate_trace(trace, case, k=self.k)
                results.append(
                    CaseEvaluationResult(
                        case_id=case.id,
                        metrics=metrics,
                        trace_id=trace.trace_id,
                    )
                )
            except Exception as exc:  # noqa: BLE001 — 单条失败不中断整集
                results.append(
                    CaseEvaluationResult(
                        case_id=case.id,
                        metrics={},
                        trace_id=getattr(
                            getattr(self.agent_runner, "last_trace", None),
                            "trace_id",
                            None,
                        ),
                        error=str(exc),
                    )
                )

        return MetricEvaluationReport.from_results(
            dataset_id=self.dataset.id,
            dataset_name=self.dataset.name,
            results=results,
            metadata={"k": self.k},
        )
