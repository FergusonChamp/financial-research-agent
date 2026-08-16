"""离线 CLI：data/chunks JSON → Embed → Qdrant。

用法:
  python scripts/index_chunks.py --input data/chunks --collection langgraph_rag_chunks
  python scripts/index_chunks.py --strategy semantic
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

from agent_base.llm.providers.qwen import resolve_qwen_api_key  # noqa: E402
from langgraph_rag.chunking import (  # noqa: E402
    SELECTABLE_CHUNK_STRATEGIES,
    normalize_chunk_strategy,
    stamp_chunk_strategy,
)
from langgraph_rag.indexing import EmbeddingIndexer, load_chunks_dir  # noqa: E402
from langgraph_rag.retrieval.embedding.openai_compatible import (  # noqa: E402
    OpenAICompatibleEmbedder,
)
from langgraph_rag.retrieval.vectorstore.qdrant import QdrantVectorStore  # noqa: E402
from langgraph_rag.runtime.config import RagRuntimeConfig  # noqa: E402

DEFAULT_INPUT = ROOT / "data" / "chunks"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="将 data/chunks 批量 embedding 并写入 Qdrant",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="chunks JSON 目录（默认 data/chunks）",
    )
    parser.add_argument(
        "--collection",
        default=None,
        help="Qdrant collection（默认读环境 / RagRuntimeConfig）",
    )
    parser.add_argument(
        "--strategy",
        default=None,
        help=(
            "写入 payload.metadata.chunk_strategy；"
            f"可选: {'|'.join(SELECTABLE_CHUNK_STRATEGIES)}"
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="每批 embed+upsert 条数（默认 10；DashScope text-embedding-v3 批上限通常为 10）",
    )
    parser.add_argument(
        "--recreate-collection",
        action="store_true",
        help="删除并重建 Qdrant collection（换 embedding 模型后必须使用）",
    )
    return parser.parse_args(argv)


async def run(args: argparse.Namespace) -> int:
    config = RagRuntimeConfig.from_env()
    updates: dict = {}
    if args.collection:
        updates["qdrant_collection"] = args.collection
    strategy: str | None = None
    if args.strategy:
        try:
            strategy = normalize_chunk_strategy(args.strategy)
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        updates["chunk_strategy"] = strategy
    if updates:
        config = config.model_copy(update=updates)

    if args.batch_size <= 0:
        print("ERROR: --batch-size 必须为正整数", file=sys.stderr)
        return 1

    api_key = resolve_qwen_api_key()
    if not api_key:
        print(
            "ERROR: 未找到 API Key。请设置 dashscope.api_key"
            "（或 DASHSCOPE_API_KEY / QWEN_API_KEY）。",
            file=sys.stderr,
        )
        return 1

    chunks, doc_count = load_chunks_dir(args.input)
    if strategy:
        chunks = stamp_chunk_strategy(chunks, strategy)
    print(f"documents: {doc_count}")
    print(f"chunks: {len(chunks)}")
    print(f"embedding_model={config.embedding_model} dim={config.embedding_dimension}")
    if strategy:
        print(f"chunk_strategy={strategy}")

    if not chunks:
        print("embedded: 0")
        print("uploaded: 0")
        return 0

    embedder = OpenAICompatibleEmbedder(
        api_key=api_key,
        model=config.embedding_model,
        dimension=config.embedding_dimension,
        base_url=config.embedding_base_url,
    )
    store = QdrantVectorStore(
        collection=config.qdrant_collection,
        url=config.qdrant_url,
        api_key=config.qdrant_api_key,
        vector_size=config.embedding_dimension,
    )
    if args.recreate_collection:
        print(f"recreate collection: {config.qdrant_collection}")
        store.recreate_collection()

    indexer = EmbeddingIndexer(embedder, store)

    uploaded = 0
    try:
        batch_size = args.batch_size
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            await indexer.index_chunks(batch)
            uploaded += len(batch)
            print(f"progress: {uploaded}/{len(chunks)}")
    finally:
        await embedder.aclose()

    print(f"embedded: {uploaded}")
    print(f"uploaded: {uploaded}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
