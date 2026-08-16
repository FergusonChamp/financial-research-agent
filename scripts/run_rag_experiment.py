"""运行单次或 baseline 网格 RAG 实验。

用法:
  python scripts/run_rag_experiment.py \\
    --dataset data/evaluation/generated_rag_questions.json \\
    --config experiments/configs/test.json

  python scripts/run_rag_experiment.py --baselines --write-baselines
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from langgraph_rag.experiments.config import (  # noqa: E402
    load_experiment_config,
    write_baseline_config_files,
)
from langgraph_rag.experiments.dataset_builder import load_experiment_dataset  # noqa: E402
from langgraph_rag.experiments.report import write_report  # noqa: E402
from langgraph_rag.experiments.runner import run_experiment  # noqa: E402

DEFAULT_DATASET = ROOT / "data" / "evaluation" / "generated_rag_questions.json"
DEFAULT_CONFIG = ROOT / "experiments" / "configs" / "test.json"
DEFAULT_OUT = ROOT / "experiments" / "results"
DEFAULT_CONFIGS = ROOT / "experiments" / "configs"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run RAG experiment benchmark")
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--force-reindex", action="store_true")
    p.add_argument(
        "--baselines",
        action="store_true",
        help="批量运行 experiments/configs/baseline_*.json",
    )
    p.add_argument(
        "--write-baselines",
        action="store_true",
        help="重新生成 baseline 配置文件",
    )
    p.add_argument(
        "--no-prepare",
        action="store_true",
        help="跳过 chunk/index 准备（仅用已有 collection）",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="仅跑前 N 条 case（冒烟）",
    )
    return p.parse_args(argv)


async def _run_one(
    dataset_path: Path,
    config_path: Path,
    out_dir: Path,
    *,
    force_reindex: bool,
    prepare: bool,
    limit: int | None,
) -> dict:
    dataset = load_experiment_dataset(dataset_path)
    if limit is not None:
        dataset = dataset.model_copy(update={"cases": dataset.cases[:limit]})
    config = load_experiment_config(config_path)
    print(f"==> {config.experiment_id}: {config.label()}")
    result = await run_experiment(
        dataset,
        config,
        repo_root=ROOT,
        out_dir=out_dir,
        force_reindex=force_reindex,
        prepare=prepare and not config.skip_prepare,
    )
    agg = result.get("aggregates") or {}
    print(
        f"    recall={agg.get('recall_at_k', 0):.3f} "
        f"precision={agg.get('precision_at_k', 0):.3f} "
        f"mrr={agg.get('mrr', 0):.3f} "
        f"latency_ms={agg.get('latency_ms', 0):.0f}"
    )
    print(f"    saved {result.get('result_path')}")
    return result


async def amain(args: argparse.Namespace) -> int:
    if args.write_baselines:
        paths = write_baseline_config_files(DEFAULT_CONFIGS)
        print(f"wrote {len(paths)} baseline configs to {DEFAULT_CONFIGS}")

    if args.baselines:
        configs = sorted(DEFAULT_CONFIGS.glob("baseline_*.json"))
        if not configs:
            print("ERROR: 无 baseline 配置；请先 --write-baselines", file=sys.stderr)
            return 1
        for cfg_path in configs:
            await _run_one(
                args.dataset,
                cfg_path,
                args.out_dir,
                force_reindex=args.force_reindex,
                prepare=not args.no_prepare,
                limit=args.limit,
            )
        report = write_report(args.out_dir)
        print(f"report: {report}")
        return 0

    await _run_one(
        args.dataset,
        args.config,
        args.out_dir,
        force_reindex=args.force_reindex,
        prepare=not args.no_prepare,
        limit=args.limit,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return asyncio.run(amain(args))


if __name__ == "__main__":
    raise SystemExit(main())
