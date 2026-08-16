"""对比 experiments/results 下的实验结果。

用法:
  python scripts/compare_rag_experiments.py --results-dir experiments/results
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from langgraph_rag.experiments.report import (  # noqa: E402
    compare_table,
    load_experiment_results,
    write_report,
)

DEFAULT_RESULTS = ROOT / "experiments" / "results"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compare RAG experiment result JSON files")
    p.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    p.add_argument(
        "--write-report",
        action="store_true",
        help="同时写入 report.md",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    results = load_experiment_results(args.results_dir)
    if not results:
        print(f"No experiment_*.json under {args.results_dir}", file=sys.stderr)
        return 1
    print(compare_table(results))
    if args.write_report:
        path = write_report(args.results_dir)
        print(f"\nreport: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
