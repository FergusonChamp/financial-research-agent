"""CLI：端到端运行 RAG Agent。

用法:
  python scripts/run_rag.py "How does LangGraph checkpoint work?"
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

try:
    from langgraph_rag.runtime import RagRuntimeConfig, create_rag_runner  # noqa: E402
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


async def _amain(query: str) -> int:
    config = RagRuntimeConfig.from_env()
    runner = create_rag_runner(config)
    answer = await runner.run(query)
    print("Question:")
    print(query)
    print()
    print("Answer:")
    print(answer)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or not str(args[0]).strip():
        print(
            '用法: python scripts/run_rag.py "Your question"',
            file=sys.stderr,
        )
        return 1
    query = " ".join(args).strip()
    return asyncio.run(_amain(query))


if __name__ == "__main__":
    raise SystemExit(main())
