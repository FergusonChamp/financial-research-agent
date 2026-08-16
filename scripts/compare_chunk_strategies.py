"""同一 dataset 对比 recursive / semantic / parent_child。

复用 Phase 14/18 experiment runner；输出 Recall@5 / MRR / Latency。

用法:
  python scripts/compare_chunk_strategies.py \\
    --dataset data/evaluation/generated_rag_questions.json \\
    --no-prepare --limit 5
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from langgraph_rag.experiments.config import ExperimentConfig  # noqa: E402
from langgraph_rag.experiments.dataset_builder import load_experiment_dataset  # noqa: E402
from langgraph_rag.experiments.report import compare_table  # noqa: E402
from langgraph_rag.experiments.runner import run_experiment  # noqa: E402

DEFAULT_DATASET = ROOT / "data" / "evaluation" / "generated_rag_questions.json"
DEFAULT_OUT = ROOT / "evaluation" / "results"


def _strategy_configs(*, top_k: int = 5) -> list[ExperimentConfig]:
    return [
        ExperimentConfig(
            experiment_id="chunk_recursive",
            chunk_strategy="recursive",
            chunk_size=800,
            chunk_overlap=100,
            top_k=top_k,
        ),
        ExperimentConfig(
            experiment_id="chunk_semantic",
            chunk_strategy="semantic",
            chunk_size=800,
            semantic_threshold=0.8,
            top_k=top_k,
        ),
        ExperimentConfig(
            experiment_id="chunk_parent_child",
            chunk_strategy="parent_child",
            parent_size=2000,
            child_size=500,
            child_overlap=50,
            expand_parent_context=True,
            top_k=top_k,
        ),
    ]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compare recursive / semantic / parent_child on one dataset",
    )
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--k", type=int, default=5, help="Recall@K / MRR 的 K")
    p.add_argument("--force-reindex", action="store_true")
    p.add_argument(
        "--no-prepare",
        action="store_true",
        help="跳过 chunk/index（使用已有 collection）",
    )
    p.add_argument("--limit", type=int, default=None, help="仅跑前 N 条 case")
    return p.parse_args(argv)


async def amain(args: argparse.Namespace) -> int:
    if not args.dataset.exists():
        print(f"ERROR: dataset not found: {args.dataset}", file=sys.stderr)
        return 1

    dataset = load_experiment_dataset(args.dataset)
    if args.limit is not None:
        dataset = dataset.model_copy(update={"cases": dataset.cases[: args.limit]})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    for config in _strategy_configs(top_k=args.k):
        print(f"==> {config.experiment_id}: {config.label()}")
        result = await run_experiment(
            dataset,
            config,
            repo_root=ROOT,
            out_dir=args.out_dir,
            force_reindex=args.force_reindex,
            prepare=not args.no_prepare and not config.skip_prepare,
        )
        results.append(result)
        agg = result.get("aggregates") or {}
        print(
            f"    Recall@{args.k}={agg.get('recall_at_k', 0):.3f} "
            f"MRR={agg.get('mrr', 0):.3f} "
            f"Latency={agg.get('latency_ms', 0):.0f} ms"
        )

    print()
    print(compare_table(results))

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    summary_path = args.out_dir / f"chunk_strategy_comparison_{stamp}.json"
    summary = {
        "dataset": str(args.dataset),
        "k": args.k,
        "metrics": ["recall_at_k", "mrr", "latency_ms"],
        "experiments": [
            {
                "experiment_id": r.get("experiment_id"),
                "label": r.get("label"),
                "chunk_strategy": (r.get("config") or {}).get("chunk_strategy"),
                "aggregates": {
                    "recall_at_k": (r.get("aggregates") or {}).get("recall_at_k"),
                    "mrr": (r.get("aggregates") or {}).get("mrr"),
                    "latency_ms": (r.get("aggregates") or {}).get("latency_ms"),
                },
            }
            for r in results
        ],
    }
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    latest = args.out_dir / "chunk_strategy_comparison_latest.json"
    latest.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved: {summary_path}")
    print(f"Saved: {latest}")
    return 0


def main(argv: list[str] | None = None) -> int:
    return asyncio.run(amain(parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
