"""Trace 指标评测单元测试（无 Qdrant / LLM / 网络）。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_base.evaluation.dataset import EvaluationCase, load_dataset
from agent_base.evaluation.metrics import (
    evaluate_trace,
    keyword_coverage,
    mean_reciprocal_rank,
    recall_at_k,
)
from agent_base.evaluation.report import (
    CaseEvaluationResult,
    MetricEvaluationReport,
    format_console,
    save_report,
)
from agent_base.evaluation.runner import EvaluationRunner
from agent_base.tracing.models import SpanRecord, TraceRecord


def _trace_with(
    *,
    chunks: list[dict],
    answer: str,
    latency_ms: float = 10.0,
) -> TraceRecord:
    return TraceRecord(
        query="q",
        status="ok",
        spans=[
            SpanRecord(
                name="retrieval",
                output={"retrieved_chunks": chunks},
                duration_ms=latency_ms / 2,
                status="ok",
            ),
            SpanRecord(
                name="generation",
                output={"answer": answer},
                duration_ms=latency_ms / 2,
                metadata={"model_alias": "chat.qwen"},
                status="ok",
            ),
        ],
    )


def test_load_dataset_object_and_array(tmp_path: Path) -> None:
    obj = tmp_path / "a.json"
    obj.write_text(
        json.dumps(
            {
                "id": "ds",
                "name": "Sample",
                "cases": [
                    {
                        "id": "1",
                        "question": "Q?",
                        "expected_sources": ["a.md"],
                        "expected_keywords": ["x"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    ds = load_dataset(obj)
    assert ds.id == "ds"
    assert ds.name == "Sample"
    assert len(ds.cases) == 1
    assert ds.cases[0].question == "Q?"

    arr = tmp_path / "b.json"
    arr.write_text(
        json.dumps(
            [
                {
                    "id": "2",
                    "question": "Q2",
                    "expected_sources": [],
                    "expected_keywords": [],
                }
            ]
        ),
        encoding="utf-8",
    )
    ds2 = load_dataset(arr)
    assert ds2.cases[0].id == "2"


def test_recall_at_k_and_mrr() -> None:
    chunks = [
        {"chunk_id": "c1", "score": 0.9, "source_path": "concepts/other.md"},
        {"chunk_id": "c2", "score": 0.8, "source_path": "concepts/overview.md"},
    ]
    assert recall_at_k(chunks, ["overview.md"], k=5) == 1.0
    assert mean_reciprocal_rank(chunks, ["overview.md"], k=5) == pytest.approx(0.5)
    assert recall_at_k(chunks, ["missing.md"], k=5) == 0.0
    assert mean_reciprocal_rank(chunks, ["missing.md"], k=5) == 0.0
    assert recall_at_k(chunks, [], k=5) == 1.0
    assert mean_reciprocal_rank(chunks, [], k=5) == 1.0


def test_keyword_coverage() -> None:
    assert keyword_coverage("hello stateful world", ["stateful", "graph"]) == 0.5
    assert keyword_coverage("has both stateful and graph", ["stateful", "graph"]) == 1.0
    assert keyword_coverage("x", []) == 1.0


def test_evaluate_trace() -> None:
    trace = _trace_with(
        chunks=[
            {"chunk_id": "c1", "score": 0.9, "source_path": "concepts/overview.md"},
        ],
        answer="LangGraph is a stateful orchestration framework for agents.",
        latency_ms=20.0,
    )
    case = EvaluationCase(
        id="001",
        question="What is LangGraph?",
        expected_sources=["overview.md"],
        expected_keywords=["stateful", "orchestration"],
    )
    metrics = evaluate_trace(trace, case, k=5)
    assert metrics["recall_at_k"] == 1.0
    assert metrics["mrr"] == 1.0
    assert metrics["keyword_coverage"] == 1.0
    assert metrics["answer_length"] > 0
    assert metrics["latency_ms"] == pytest.approx(20.0)


@pytest.mark.asyncio
async def test_evaluation_runner_with_mock() -> None:
    from agent_base.evaluation.dataset import EvaluationDataset

    class FakeRunner:
        def __init__(self) -> None:
            self.last_trace: TraceRecord | None = None

        async def run(self, query: str) -> str:
            self.last_trace = _trace_with(
                chunks=[
                    {
                        "chunk_id": "c1",
                        "score": 0.9,
                        "source_path": "concepts/overview.md",
                    }
                ],
                answer="stateful graph agent",
            )
            return "stateful graph agent"

    dataset = EvaluationDataset(
        id="t",
        name="t",
        cases=[
            EvaluationCase(
                id="1",
                question="What is LangGraph?",
                expected_sources=["overview.md"],
                expected_keywords=["stateful", "graph"],
            )
        ],
    )
    report = await EvaluationRunner(dataset, FakeRunner(), k=5).evaluate()
    assert report.case_count == 1
    assert report.aggregates["recall_at_k"] == 1.0
    assert report.aggregates["keyword_coverage"] == 1.0
    assert report.results[0].trace_id


def test_report_console_and_save(tmp_path: Path) -> None:
    report = MetricEvaluationReport.from_results(
        dataset_id="rag_testset",
        dataset_name="rag_testset",
        results=[
            CaseEvaluationResult(
                case_id="1",
                metrics={
                    "recall_at_k": 1.0,
                    "mrr": 1.0,
                    "keyword_coverage": 0.5,
                    "answer_length": 10.0,
                    "latency_ms": 1000.0,
                },
                trace_id="tid",
            )
        ],
    )
    text = format_console(report)
    assert "RAG Evaluation" in text
    assert "Recall@K" in text
    path = save_report(report, tmp_path / "latest.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["aggregates"]["recall_at_k"] == 1.0
    assert data["case_count"] == 1
