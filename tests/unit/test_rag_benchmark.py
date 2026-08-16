"""Phase 19 RAG Benchmark 单元测试（无 Qdrant / 真 embedding / LLM）。"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from agent_base.tracing.models import SpanRecord, TraceRecord
from langgraph_rag.chunking import (
    ParentChildChunkingStrategy,
    SemanticChunkingStrategy,
    create_chunker,
)
from langgraph_rag.chunking.base import ChunkerConfig
from langgraph_rag.context.converters import vector_results_to_context_items
from langgraph_rag.experiments.config import (
    ExperimentConfig,
    generate_benchmark_configs,
    load_experiment_config,
    save_experiment_config,
)
from langgraph_rag.experiments.dataset_builder import (
    ExperimentCase,
    ExperimentDataset,
    load_experiment_dataset,
    validate_dataset_balance,
)
from langgraph_rag.experiments.metrics import compute_case_metrics
from langgraph_rag.experiments.report import write_latest_summary, write_report
from langgraph_rag.experiments.runner import run_experiment_with_mock_runner
from langgraph_rag.retrieval.schema import CleanDocument, DocumentMetadata
from langgraph_rag.retrieval.vectorstore.schema import VectorSearchResult


def _doc(content: str) -> CleanDocument:
    return CleanDocument(
        id="d1",
        content=content,
        metadata=DocumentMetadata(
            source="concepts/sample.md",
            title="Sample",
            category="concepts",
            relative_path="concepts/sample.md",
        ),
    )


def test_benchmark_dataset_loader() -> None:
    root = Path(__file__).resolve().parents[2]
    path = root / "data" / "evaluation" / "rag_benchmark_questions.json"
    assert path.is_file()
    ds = load_experiment_dataset(path)
    assert 50 <= len(ds.cases) <= 100
    assert validate_dataset_balance(ds) == []
    case = ds.cases[0]
    assert case.type
    assert case.expected_keywords
    assert case.reference_answer


def test_chunk_strategy_integration() -> None:
    assert create_chunker("recursive") is not None
    assert create_chunker("parent_child") is not None

    def embed_fn(texts: list[str]) -> list[list[float]]:
        return [[float(i), 0.0] for i, _ in enumerate(texts)]

    sem = SemanticChunkingStrategy(
        ChunkerConfig(semantic_threshold=0.5),
        embed_fn=embed_fn,
    )
    chunks = sem.chunk(_doc("One. Two. Three."))
    assert chunks
    assert chunks[0].chunker_type == "semantic"

    pc = ParentChildChunkingStrategy(
        ChunkerConfig(parent_size=400, child_size=150, child_overlap=10)
    )
    kids = pc.chunk(_doc("y" * 900))
    assert kids
    assert kids[0].parent_id
    assert "parent_content" in kids[0].metadata


def test_parent_expand_context() -> None:
    results = [
        VectorSearchResult(
            chunk_id="c1",
            score=0.9,
            content="child text",
            metadata={"parent_content": "FULL PARENT", "source_path": "a.md"},
        )
    ]
    items = vector_results_to_context_items(results, expand_parent_context=True)
    assert items[0].content == "FULL PARENT"
    items2 = vector_results_to_context_items(results, expand_parent_context=False)
    assert items2[0].content == "child text"


def test_experiment_config_loading(tmp_path: Path) -> None:
    cfg = ExperimentConfig(
        experiment_id="recursive_top5",
        chunk_strategy="recursive",
        top_k=5,
    )
    path = save_experiment_config(cfg, tmp_path / "c.json")
    loaded = load_experiment_config(path)
    assert loaded.top_k == 5
    configs = generate_benchmark_configs()
    ids = {c.experiment_id for c in configs}
    assert "recursive_top5" in ids
    assert "semantic_top5" in ids
    assert "parent_child_top5" in ids


def test_metric_calculation_with_keywords() -> None:
    case = ExperimentCase(
        id="001",
        question="q",
        reference_answer="LangGraph orchestration persistence",
        expected_sources=["concepts/persistence.md"],
        expected_keywords=["langgraph", "persistence"],
        type="factual",
    )
    trace = TraceRecord(
        query="q",
        status="ok",
        spans=[
            SpanRecord(
                name="retrieval",
                start_time=datetime.now(UTC),
                duration_ms=10,
                output={
                    "retrieved_chunks": [
                        {
                            "chunk_id": "c1",
                            "score": 0.9,
                            "source_path": "concepts/persistence.md",
                        }
                    ]
                },
                status="ok",
            ),
            SpanRecord(
                name="generation",
                start_time=datetime.now(UTC),
                duration_ms=20,
                output={"answer": "LangGraph uses persistence for threads."},
                status="ok",
            ),
        ],
    )
    m = compute_case_metrics(trace, case, k=5)
    assert m["recall_at_k"] == 1.0
    assert m["keyword_coverage"] == 1.0


@pytest.mark.asyncio
async def test_mock_benchmark_runner(tmp_path: Path) -> None:
    ds = ExperimentDataset(
        dataset_name="b",
        cases=[
            ExperimentCase(
                id="001",
                question="What is checkpoint?",
                reference_answer="Checkpoint stores graph state.",
                expected_sources=["concepts/persistence.md"],
                expected_keywords=["checkpoint", "state"],
                type="factual",
            )
        ],
    )
    cfg = ExperimentConfig(experiment_id="recursive_top5", top_k=5)

    async def run_fn(query: str):
        return "Checkpoint stores graph state.", TraceRecord(
            query=query,
            status="ok",
            spans=[
                SpanRecord(
                    name="retrieval",
                    duration_ms=40,
                    output={
                        "retrieved_chunks": [
                            {
                                "chunk_id": "c1",
                                "score": 0.9,
                                "source_path": "concepts/persistence.md",
                            }
                        ]
                    },
                    status="ok",
                ),
                SpanRecord(
                    name="generation",
                    duration_ms=60,
                    output={"answer": "Checkpoint stores graph state."},
                    status="ok",
                ),
            ],
        )

    summary = await run_experiment_with_mock_runner(
        ds, cfg, out_dir=tmp_path, run_fn=run_fn
    )
    assert summary["aggregates"]["recall"] == 1.0
    write_latest_summary([summary], tmp_path)
    latest = json.loads((tmp_path / "latest.json").read_text(encoding="utf-8"))
    assert latest["experiments"][0]["metrics"]["recall"] == 1.0
    report = write_report(tmp_path)
    text = report.read_text(encoding="utf-8")
    assert "Best by composite score" in text or "Best Retrieval" in text
    assert "Best Latency" in text
    assert (tmp_path / "ranking.md").is_file()
