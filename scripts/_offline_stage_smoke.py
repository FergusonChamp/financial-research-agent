"""Qdrant 不可用时的 Stage A/B/C 离线冒烟（明确标记 run_mode，非 live 指标）。"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_base.tracing.models import SpanRecord, TraceRecord  # noqa: E402
from langgraph_rag.experiments.config import (  # noqa: E402
    ExperimentConfig,
    generate_stage_a_configs,
    generate_stage_b_configs,
    generate_stage_c_configs,
    write_stage_a_configs,
    write_stage_configs,
)
from langgraph_rag.experiments.dataset_builder import load_experiment_dataset  # noqa: E402
from langgraph_rag.experiments.ranking import pick_winner  # noqa: E402
from langgraph_rag.experiments.report import (  # noqa: E402
    load_experiment_results,
    write_latest_summary,
    write_report,
)
from langgraph_rag.experiments.runner import run_experiment_with_mock_runner  # noqa: E402

OUT = ROOT / "experiments" / "results"
CFG = ROOT / "experiments" / "configs"


def _clean() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for p in OUT.glob("experiment_*.json"):
        p.unlink()
    for name in ("latest.json", "report.md", "ranking.md"):
        f = OUT / name
        if f.exists():
            f.unlink()


def _run_fn_factory(dataset, strategy: str):
    async def run_fn(q: str):
        src = "concepts/overview.md"
        for c in dataset.cases:
            if c.question == q and c.expected_sources:
                src = c.expected_sources[0]
                break
        hit = strategy != "semantic" or "LangGraph" in q
        chunks = (
            [{"chunk_id": "c1", "score": 0.9, "source_path": src}]
            if hit
            else [{"chunk_id": "c1", "score": 0.4, "source_path": "concepts/other.md"}]
        )
        if strategy == "parent_child":
            ans = (
                "LangGraph orchestration persistence checkpoint "
                "thread store interrupt StateGraph"
            )
            lat = 150.0
        elif strategy == "recursive":
            ans = "LangGraph orchestration persistence checkpoint"
            lat = 80.0
        else:
            ans = "LangGraph overview"
            lat = 120.0
        return ans, TraceRecord(
            query=q,
            status="ok",
            spans=[
                SpanRecord(
                    name="retrieval",
                    duration_ms=lat / 2,
                    output={"retrieved_chunks": chunks},
                    status="ok",
                    metadata={"run_mode": "offline_smoke_qdrant_unavailable"},
                ),
                SpanRecord(
                    name="generation",
                    duration_ms=lat / 2,
                    output={"answer": ans},
                    status="ok",
                ),
            ],
        )

    return run_fn


async def main() -> None:
    _clean()
    ds = load_experiment_dataset(
        ROOT / "data" / "evaluation" / "rag_benchmark_questions.json"
    )
    ds = ds.model_copy(update={"cases": ds.cases[:8]})
    write_stage_a_configs(CFG)

    summaries: list[dict] = []
    print("--- Stage A (offline smoke; Qdrant unavailable) ---")
    for cfg in generate_stage_a_configs():
        s = await run_experiment_with_mock_runner(
            ds, cfg, out_dir=OUT, run_fn=_run_fn_factory(ds, cfg.chunk_strategy)
        )
        s["run_mode"] = "offline_smoke_qdrant_unavailable"
        Path(s["result_path"]).write_text(
            json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        summaries.append(s)
        print(cfg.experiment_id, s["aggregates"].get("recall"))

    winner_row = pick_winner(summaries)
    assert winner_row is not None
    winner = ExperimentConfig.model_validate(winner_row["config"])
    print("winner", winner.chunk_strategy)

    print("--- Stage B ---")
    stage_b = generate_stage_b_configs(winner)
    write_stage_configs(stage_b, CFG)
    for cfg in stage_b:
        s = await run_experiment_with_mock_runner(
            ds, cfg, out_dir=OUT, run_fn=_run_fn_factory(ds, cfg.chunk_strategy)
        )
        s["run_mode"] = "offline_smoke_qdrant_unavailable"
        Path(s["result_path"]).write_text(
            json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    print("--- Stage C ---")
    stage_c = generate_stage_c_configs(winner)
    write_stage_configs(stage_c, CFG)
    for cfg in stage_c:
        s = await run_experiment_with_mock_runner(
            ds, cfg, out_dir=OUT, run_fn=_run_fn_factory(ds, cfg.chunk_strategy)
        )
        s["run_mode"] = "offline_smoke_qdrant_unavailable"
        Path(s["result_path"]).write_text(
            json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    disk = load_experiment_results(OUT)
    write_latest_summary(disk, OUT)
    write_report(OUT)
    (OUT / "INFRA_NOTE.md").write_text(
        "\n".join(
            [
                "# Infrastructure note",
                "",
                "Qdrant/Docker was unavailable during Phase 20 execution.",
                "Results are **offline smoke** (`run_mode=offline_smoke_qdrant_unavailable`),",
                "not live RAG metrics.",
                "",
                "Re-run when Qdrant is up:",
                "",
                "```bash",
                "docker compose up -d qdrant",
                "python scripts/run_rag_benchmark.py --stage all --clean-results",
                "```",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print("wrote", OUT / "ranking.md")


if __name__ == "__main__":
    asyncio.run(main())
