"""一次性准备 三种切分策略对应的 Qdrant collection。

用法:
  python scripts/prepare_indexes.py
  python scripts/prepare_indexes.py --force-reindex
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

from langgraph_rag.experiments.config import ExperimentConfig  # noqa: E402
from langgraph_rag.experiments.index_prep import prepare_index_if_needed  # noqa: E402
from langgraph_rag.runtime.config import RagRuntimeConfig  # noqa: E402
from rag_app.chunk_params import experiment_config_for_strategy  # noqa: E402


def _configs() -> list[ExperimentConfig]:
    return [
        experiment_config_for_strategy("recursive"),
        experiment_config_for_strategy("semantic"),
        experiment_config_for_strategy("parent_child"),
    ]


async def main(*, force_reindex: bool) -> int:
    runtime = RagRuntimeConfig.from_env()
    for cfg in _configs():
        print(f"==> {cfg.chunk_strategy} → {cfg.collection_name}")
        result = await prepare_index_if_needed(
            cfg,
            runtime,
            repo_root=ROOT,
            force_reindex=force_reindex,
        )
        print(f"    {result}")
    print("Done. Start with: python scripts/run_app.py")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare chunk-strategy indexes")
    p.add_argument(
        "--force-reindex",
        action="store_true",
        help="即使 collection 已存在也重建",
    )
    return p.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    raise SystemExit(asyncio.run(main(force_reindex=args.force_reindex)))
