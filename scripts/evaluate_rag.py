"""CLI：跑 RAG 评测集并输出报告。

用法:
  python scripts/evaluate_rag.py
  python scripts/evaluate_rag.py --dataset data/evaluation/rag_testset.json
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

DEFAULT_DATASET = ROOT / "data" / "evaluation" / "rag_testset.json"
DEFAULT_OUT = ROOT / "evaluation" / "results" / "latest.json"

try:
    from agent_base.evaluation.report import format_console, save_report  # noqa: E402
    from langgraph_rag.evaluation import run_rag_evaluation  # noqa: E402
    from langgraph_rag.runtime import RagRuntimeConfig  # noqa: E402
except ImportError as exc:
    msg = str(exc)
    if "langgraph" in msg.lower():
        print(
            "缺少依赖 langgraph。请先执行:\n"
            '  pip install -e ".[workflow,retrieval]"',
            file=sys.stderr,
        )
        raise SystemExit(1) from exc
    raise


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RAG evaluation dataset")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
        help="评测集 JSON 路径",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUT,
        help="报告 JSON 输出路径",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="Recall@K / MRR 的 K（默认 5）",
    )
    return parser.parse_args(argv)


async def _amain(args: argparse.Namespace) -> int:
    if not args.dataset.exists():
        print(f"ERROR: dataset not found: {args.dataset}", file=sys.stderr)
        return 1

    config = RagRuntimeConfig.from_env()
    report = await run_rag_evaluation(args.dataset, config=config, k=args.k)
    print(format_console(report))
    path = save_report(report, args.output)
    print()
    print(f"Saved: {path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return asyncio.run(_amain(args))


if __name__ == "__main__":
    raise SystemExit(main())
