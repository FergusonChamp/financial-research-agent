"""MetricEvaluationReport：聚合指标 + 控制台/JSON 输出。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class CaseEvaluationResult(BaseModel):
    """单条用例评测结果。"""

    case_id: str
    metrics: dict[str, float] = Field(default_factory=dict)
    trace_id: str | None = None
    error: str | None = None


class MetricEvaluationReport(BaseModel):
    """基于 Trace 指标的评测报告（与 ExactMatch EvaluationReport 并存）。"""

    dataset_id: str = ""
    dataset_name: str = ""
    case_count: int = 0
    aggregates: dict[str, float] = Field(default_factory=dict)
    results: list[CaseEvaluationResult] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_results(
        cls,
        *,
        dataset_id: str,
        dataset_name: str,
        results: list[CaseEvaluationResult],
        metadata: dict[str, Any] | None = None,
    ) -> MetricEvaluationReport:
        keys = (
            "recall_at_k",
            "mrr",
            "keyword_coverage",
            "answer_length",
            "latency_ms",
        )
        aggregates: dict[str, float] = {}
        if results:
            for key in keys:
                vals = [r.metrics.get(key, 0.0) for r in results if not r.error]
                if vals:
                    aggregates[key] = sum(vals) / len(vals)
                else:
                    aggregates[key] = 0.0
        else:
            aggregates = {k: 0.0 for k in keys}

        return cls(
            dataset_id=dataset_id,
            dataset_name=dataset_name,
            case_count=len(results),
            aggregates=aggregates,
            results=results,
            metadata=dict(metadata or {}),
        )


def format_console(report: MetricEvaluationReport) -> str:
    """控制台可读摘要。"""
    agg = report.aggregates
    latency_s = float(agg.get("latency_ms", 0.0)) / 1000.0
    lines = [
        "====================",
        "RAG Evaluation",
        "====================",
        "",
        f"Dataset: {report.dataset_name or report.dataset_id}",
        f"Cases: {report.case_count}",
        "",
        "Retrieval:",
        f"  Recall@K: {agg.get('recall_at_k', 0.0):.4f}",
        f"  MRR: {agg.get('mrr', 0.0):.4f}",
        "",
        "Generation:",
        f"  Keyword Coverage: {agg.get('keyword_coverage', 0.0):.4f}",
        f"  Avg Answer Length: {agg.get('answer_length', 0.0):.1f}",
        "",
        f"Average latency: {latency_s:.3f}s",
    ]
    return "\n".join(lines)


def save_report(report: MetricEvaluationReport, path: str | Path) -> Path:
    """写入 JSON 报告。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return p
