"""Phase 18 实验框架单元测试（无 Qdrant / LLM / 网络）。"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from agent_base.tracing.models import SpanRecord, TraceRecord
from langgraph_rag.experiments.config import (
    ExperimentConfig,
    derive_collection_name,
    generate_baseline_configs,
    load_experiment_config,
    save_experiment_config,
)
from langgraph_rag.experiments.dataset_builder import (
    ExperimentCase,
    ExperimentDataset,
    load_experiment_dataset,
    validate_dataset_balance,
)
from langgraph_rag.experiments.metrics import (
    compute_case_metrics,
    precision_at_k,
)
from langgraph_rag.experiments.report import (
    build_report_markdown,
    compare_table,
    write_report,
)
from langgraph_rag.experiments.runner import run_experiment_with_mock_runner


def _trace_with_retrieval(
    *,
    sources: list[str],
    answer: str,
    latency: float = 100.0,
) -> TraceRecord:
    chunks = [
        {"chunk_id": f"c{i}", "score": 0.9 - i * 0.1, "source_path": s}
        for i, s in enumerate(sources)
    ]
    return TraceRecord(
        query="q",
        status="ok",
        spans=[
            SpanRecord(
                name="retrieval",
                start_time=datetime.now(UTC),
                end_time=datetime.now(UTC),
                duration_ms=latency / 2,
                output={"retrieved_chunks": chunks},
                status="ok",
            ),
            SpanRecord(
                name="generation",
                start_time=datetime.now(UTC),
                end_time=datetime.now(UTC),
                duration_ms=latency / 2,
                output={"answer": answer},
                status="ok",
            ),
        ],
    )


def test_dataset_loading(tmp_path: Path) -> None:
    payload = {
        "dataset_name": "t",
        "cases": [
            {
                "id": "001",
                "question": "What is LangGraph?",
                "reference_answer": "LangGraph is an orchestration framework.",
                "expected_sources": ["concepts/overview.md"],
                "category": "concept",
                "difficulty": "easy",
            }
        ],
    }
    path = tmp_path / "ds.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    ds = load_experiment_dataset(path)
    assert ds.dataset_name == "t"
    assert len(ds.cases) == 1
    assert ds.cases[0].expected_sources == ["concepts/overview.md"]


def test_generated_dataset_balance() -> None:
    root = Path(__file__).resolve().parents[2]
    path = root / "data" / "evaluation" / "generated_rag_questions.json"
    if not path.is_file():
        pytest.skip("generated dataset missing")
    ds = load_experiment_dataset(path)
    assert len(ds.cases) >= 50
    assert validate_dataset_balance(ds) == []


def test_config_parsing(tmp_path: Path) -> None:
    cfg = ExperimentConfig(
        experiment_id="e1",
        chunk_strategy="markdown",
        chunk_size=800,
        chunk_overlap=100,
        retrieval_strategy="dense",
        top_k=5,
    )
    assert cfg.collection_name == derive_collection_name("markdown", 800, 100)
    path = save_experiment_config(cfg, tmp_path / "c.json")
    loaded = load_experiment_config(path)
    assert loaded.chunk_strategy == "markdown"
    assert loaded.top_k == 5


def test_baseline_grid_nonempty() -> None:
    configs = generate_baseline_configs()
    assert len(configs) >= 8
    strategies = {c.chunk_strategy for c in configs}
    assert {"recursive", "fixed", "markdown"} <= strategies


def test_metric_calculation() -> None:
    case = ExperimentCase(
        id="001",
        question="q",
        reference_answer="LangGraph orchestration persistence checkpoint",
        expected_sources=["concepts/persistence.md"],
        category="concept",
        difficulty="easy",
    )
    trace = _trace_with_retrieval(
        sources=["concepts/persistence.md", "how_to/other.md"],
        answer="LangGraph orchestration uses persistence and checkpoint.",
    )
    metrics = compute_case_metrics(trace, case, k=5)
    assert metrics["recall_at_k"] == 1.0
    assert metrics["hit_rate"] == 1.0
    assert metrics["mrr"] == 1.0
    assert metrics["precision_at_k"] == 0.5
    assert metrics["keyword_coverage"] > 0.0
    assert metrics["answer_length"] > 0
    assert metrics["latency_ms"] > 0

    empty_prec = precision_at_k([], ["concepts/persistence.md"], k=5)
    assert empty_prec == 0.0


@pytest.mark.asyncio
async def test_experiment_runner_mock(tmp_path: Path) -> None:
    ds = ExperimentDataset(
        dataset_name="mock",
        cases=[
            ExperimentCase(
                id="001",
                question="What is checkpoint?",
                reference_answer="Checkpoint stores graph state for a thread.",
                expected_sources=["concepts/persistence.md"],
                category="concept",
                difficulty="easy",
            )
        ],
    )
    cfg = ExperimentConfig(experiment_id="mock_001", top_k=3)

    async def run_fn(query: str):
        trace = _trace_with_retrieval(
            sources=["concepts/persistence.md"],
            answer="Checkpoint stores graph state for a thread.",
        )
        return "Checkpoint stores graph state for a thread.", trace

    summary = await run_experiment_with_mock_runner(
        ds, cfg, out_dir=tmp_path, run_fn=run_fn
    )
    assert summary["case_count"] == 1
    assert Path(summary["result_path"]).is_file()
    assert summary["aggregates"]["recall_at_k"] == 1.0


def test_report_generation(tmp_path: Path) -> None:
    rows = [
        {
            "experiment_id": "a",
            "label": "recursive dense k5",
            "config": {
                "chunk_strategy": "recursive",
                "chunk_size": 800,
                "chunk_overlap": 100,
                "retrieval_strategy": "dense",
                "top_k": 5,
            },
            "aggregates": {
                "recall_at_k": 0.8,
                "precision_at_k": 0.5,
                "mrr": 0.7,
                "latency_ms": 5000,
            },
        },
        {
            "experiment_id": "b",
            "label": "markdown dense k5",
            "config": {
                "chunk_strategy": "markdown",
                "chunk_size": 800,
                "chunk_overlap": 100,
                "retrieval_strategy": "dense",
                "top_k": 5,
            },
            "aggregates": {
                "recall_at_k": 0.88,
                "precision_at_k": 0.61,
                "mrr": 0.75,
                "latency_ms": 6000,
            },
        },
    ]
    for row in rows:
        (tmp_path / f"experiment_{row['experiment_id']}.json").write_text(
            json.dumps(row), encoding="utf-8"
        )
    table = compare_table(rows)
    assert "Recall" in table
    assert "markdown" in table
    md = build_report_markdown(rows)
    assert "Primary Metrics" in md or "Best by composite score" in md
    assert "Best Latency" in md or "Secondary" in md
    report = write_report(tmp_path)
    assert report.is_file()
    assert (tmp_path / "ranking.md").is_file()
    text = report.read_text(encoding="utf-8")
    assert "Primary" in text or "Recall" in text
