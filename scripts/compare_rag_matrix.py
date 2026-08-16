"""跑 chunk × retrieval × rerank 组合矩阵并写报告。

用法:
  python scripts/compare_rag_matrix.py --limit 3 --no-prepare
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

from langgraph_rag.experiments.config import generate_matrix_configs  # noqa: E402
from langgraph_rag.experiments.dataset_builder import load_experiment_dataset  # noqa: E402
from langgraph_rag.experiments.report import compare_table  # noqa: E402
from langgraph_rag.experiments.runner import run_experiment  # noqa: E402

# 与 Stage benchmark 共用 canonical 题集，保证指标可比
DEFAULT_DATASET = ROOT / "data" / "evaluation" / "rag_benchmark_questions.json"
DEFAULT_OUT = ROOT / "evaluation" / "results"
EXP_OUT = ROOT / "experiments" / "results"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="RAG chunk×retrieval×rerank matrix")
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--force-reindex", action="store_true")
    p.add_argument("--no-prepare", action="store_true")
    return p.parse_args(argv)


async def amain(args: argparse.Namespace) -> int:
    if not args.dataset.exists():
        print(f"ERROR: dataset not found: {args.dataset}", file=sys.stderr)
        return 1
    dataset = load_experiment_dataset(args.dataset)
    if args.limit is not None:
        dataset = dataset.model_copy(update={"cases": dataset.cases[: args.limit]})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    EXP_OUT.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    for config in generate_matrix_configs():
        print(f"==> {config.experiment_id}: {config.label()}")
        result = await run_experiment(
            dataset,
            config,
            repo_root=ROOT,
            out_dir=EXP_OUT,
            force_reindex=args.force_reindex,
            prepare=not args.no_prepare and not config.skip_prepare,
        )
        results.append(result)
        agg = result.get("aggregates") or {}
        print(
            f"    Recall@5={agg.get('recall_at_k', 0):.3f} "
            f"MRR={agg.get('mrr', 0):.3f} "
            f"Latency={agg.get('latency_ms', 0):.0f} ms "
            f"Citation={agg.get('citation_accuracy', 0):.3f}"
        )

    print()
    print(compare_table(results))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    summary = {
        "kind": "matrix",
        "result_type": "matrix",
        "dataset": str(args.dataset),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "metrics": ["recall_at_k", "mrr", "latency_ms", "citation_accuracy"],
        "experiments": [
            {
                "experiment_id": r.get("experiment_id"),
                "label": r.get("label"),
                "config": r.get("config"),
                "aggregates": {
                    "recall_at_k": (r.get("aggregates") or {}).get("recall_at_k"),
                    "mrr": (r.get("aggregates") or {}).get("mrr"),
                    "latency_ms": (r.get("aggregates") or {}).get("latency_ms"),
                    "citation_accuracy": (r.get("aggregates") or {}).get(
                        "citation_accuracy"
                    ),
                },
            }
            for r in results
        ],
    }
    for name in (
        f"rag_matrix_{stamp}.json",
        "rag_matrix_latest.json",
        "latest.json",
    ):
        path = args.out_dir / name
        path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved: {path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    return asyncio.run(amain(parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
