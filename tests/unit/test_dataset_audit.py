"""Phase 20：dataset audit / ranking / stage configs 单元测试。"""

from __future__ import annotations

from pathlib import Path

from langgraph_rag.experiments.config import (
    ExperimentConfig,
    generate_stage_a_configs,
    generate_stage_b_configs,
    generate_stage_c_configs,
)
from langgraph_rag.experiments.dataset_audit import (
    audit_case,
    audit_dataset,
    format_dataset_report_md,
)
from langgraph_rag.experiments.dataset_builder import ExperimentCase, ExperimentDataset
from langgraph_rag.experiments.ranking import (
    composite_score,
    format_ranking_md,
    pick_winner,
    rank_experiments,
)


def test_audit_valid_and_invalid(tmp_path: Path) -> None:
    kb = tmp_path / "kb"
    (kb / "concepts").mkdir(parents=True)
    (kb / "concepts" / "overview.md").write_text("LangGraph overview", encoding="utf-8")
    (kb / "concepts" / "persistence.md").write_text("checkpoint", encoding="utf-8")

    good = ExperimentCase(
        id="001",
        question="What is LangGraph?",
        reference_answer="orchestration",
        expected_sources=["concepts/overview.md"],
        expected_keywords=["langgraph"],
        type="factual",
    )
    bad_missing = ExperimentCase(
        id="002",
        question="Missing source?",
        reference_answer="x",
        expected_sources=["concepts/nope.md"],
        type="factual",
    )
    negative_ok = ExperimentCase(
        id="003",
        question="Capital of Mars?",
        reference_answer="not in KB",
        expected_sources=[],
        type="negative",
    )
    multi_bad = ExperimentCase(
        id="004",
        question="multi",
        reference_answer="a b",
        expected_sources=["concepts/overview.md"],
        type="multi_hop",
    )
    multi_ok = ExperimentCase(
        id="005",
        question="multi ok",
        reference_answer="a b",
        expected_sources=["concepts/overview.md", "concepts/persistence.md"],
        type="multi_hop",
    )

    r1 = audit_case(good, kb_root=kb)
    assert r1["valid"] is True
    assert "concepts/overview.md" in r1["matched_sources"]

    r2 = audit_case(bad_missing, kb_root=kb)
    assert r2["valid"] is False
    assert any("missing_source" in i for i in r2["issues"])

    assert audit_case(negative_ok, kb_root=kb)["valid"] is True
    assert audit_case(multi_bad, kb_root=kb)["valid"] is False
    assert audit_case(multi_ok, kb_root=kb)["valid"] is True

    ds = ExperimentDataset(
        dataset_name="t",
        cases=[good, bad_missing, negative_ok, multi_bad, multi_ok],
    )
    audit = audit_dataset(ds, kb_root=kb)
    assert audit["invalid_count"] == 2
    md = format_dataset_report_md(audit)
    assert "Invalid questions" in md
    assert "factual" in md or "category" in md.lower() or "type" in md


def test_stage_a_temp_zero() -> None:
    configs = generate_stage_a_configs()
    assert len(configs) == 3
    assert {c.chunk_strategy for c in configs} == {
        "recursive",
        "semantic",
        "parent_child",
    }
    assert all(c.temperature == 0.0 for c in configs)
    assert all(c.top_k == 5 for c in configs)
    pc = next(c for c in configs if c.chunk_strategy == "parent_child")
    assert pc.expand_parent_context is True


def test_stage_b_c_from_winner() -> None:
    winner = ExperimentConfig(
        experiment_id="stage_a_recursive",
        chunk_strategy="recursive",
        chunk_size=800,
        chunk_overlap=100,
        top_k=5,
        temperature=0.0,
    )
    b = generate_stage_b_configs(winner)
    assert [c.top_k for c in b] == [3, 5, 8, 10]
    c = generate_stage_c_configs(winner)
    assert {x.max_context_length for x in c} >= {2000, 4000, 8000}

    pc_winner = ExperimentConfig(
        experiment_id="stage_a_parent_child",
        chunk_strategy="parent_child",
        parent_size=2000,
        child_size=500,
        expand_parent_context=True,
        top_k=5,
        temperature=0.0,
    )
    c2 = generate_stage_c_configs(pc_winner)
    expand_ids = [x.experiment_id for x in c2 if "expand" in x.experiment_id]
    assert any("true" in i for i in expand_ids)
    assert any("false" in i for i in expand_ids)


def test_ranking_formula_and_none_citation() -> None:
    rows = [
        {
            "experiment_id": "a",
            "label": "recursive k5",
            "config": {"chunk_strategy": "recursive", "top_k": 5},
            "aggregates": {
                "recall": 0.8,
                "mrr": 0.7,
                "keyword": 0.9,
                "citation_accuracy": None,
                "latency_ms": 1000,
            },
        },
        {
            "experiment_id": "b",
            "label": "parent_child k5",
            "config": {
                "chunk_strategy": "parent_child",
                "top_k": 5,
                "expand_parent_context": True,
            },
            "aggregates": {
                "recall": 0.9,
                "mrr": 0.8,
                "keyword": 0.85,
                "citation_accuracy": 0.5,
                "latency_ms": 2000,
            },
        },
    ]
    # None citation → 0
    s0 = composite_score(rows[0], max_latency_ms=2000)
    expected = 0.35 * 0.8 + 0.25 * 0.7 + 0.20 * 0.0 + 0.10 * 0.9 - 0.10 * 0.5
    assert abs(s0 - expected) < 1e-6

    ranked = rank_experiments(rows)
    assert ranked[0]["experiment_id"] == "b"
    winner = pick_winner(rows)
    assert winner is not None
    assert winner["experiment_id"] == "b"
    md = format_ranking_md(rows)
    assert "Rank" in md
    assert "Best configuration" in md
