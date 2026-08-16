"""审计 RAG benchmark 评测集并写出 dataset_report.md。

用法:
  python scripts/audit_rag_dataset.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from langgraph_rag.experiments.dataset_audit import run_audit_to_dir  # noqa: E402

DEFAULT_DATASET = ROOT / "data" / "evaluation" / "rag_benchmark_questions.json"
DEFAULT_OUT = ROOT / "experiments" / "results"
DEFAULT_KB = ROOT / "data" / "knowledge_base" / "langgraph"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Audit RAG evaluation dataset vs KB")
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--kb-root", type=Path, default=DEFAULT_KB)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.dataset.is_file():
        print(f"ERROR: dataset missing: {args.dataset}", file=sys.stderr)
        return 1
    audit = run_audit_to_dir(args.dataset, args.out_dir, kb_root=args.kb_root)
    print(
        f"total={audit['total']} valid={audit['valid_count']} "
        f"invalid={audit['invalid_count']}"
    )
    print(f"wrote {args.out_dir / 'dataset_audit.json'}")
    print(f"wrote {args.out_dir / 'dataset_report.md'}")
    return 0 if audit["invalid_count"] == 0 else 0  # 仅标记，不失败


if __name__ == "__main__":
    raise SystemExit(main())
