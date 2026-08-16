"""离线 Chunk 索引 CLI：processed_documents -> data/chunks。

模拟批处理索引任务；不负责 embedding / 向量入库。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agent_base.llm.providers.qwen import resolve_qwen_api_key  # noqa: E402
from langgraph_rag.chunking import (  # noqa: E402
    SELECTABLE_CHUNK_STRATEGIES,
    STRATEGY_NAMES,
    create_chunker,
    select_chunk_strategy,
    stamp_chunk_strategy,
)
from langgraph_rag.experiments.index_prep import _sync_embed_fn  # noqa: E402
from langgraph_rag.retrieval.chunkers.base import ChunkerConfig  # noqa: E402
from langgraph_rag.retrieval.embedding.openai_compatible import (  # noqa: E402
    OpenAICompatibleEmbedder,
)
from langgraph_rag.retrieval.indexing import (  # noqa: E402
    DocumentChunkIndexer,
    load_clean_document,
    save_document_chunks,
)
from langgraph_rag.runtime.config import RagRuntimeConfig  # noqa: E402

DEFAULT_INPUT = ROOT / "data" / "processed_documents"
DEFAULT_OUTPUT = ROOT / "data" / "chunks"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析 CLI 参数。"""
    parser = argparse.ArgumentParser(
        description="将 processed_documents 批量切块并写入 data/chunks/",
    )
    parser.add_argument(
        "--strategy",
        default=None,
        help=f"切块策略（优先）：{', '.join(STRATEGY_NAMES)}",
    )
    parser.add_argument(
        "--chunker",
        default="recursive",
        help=(
            "切块策略名称（与 --strategy 同义；同时指定时以 --strategy 为准），"
            f"可选: {', '.join(STRATEGY_NAMES)}"
        ),
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT,
        help="CleanDocument JSON 输入目录",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Chunk JSON 输出目录",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="覆盖 ChunkerConfig.chunk_size",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=None,
        help="覆盖 ChunkerConfig.chunk_overlap",
    )
    return parser.parse_args(argv)


def resolve_strategy_name(args: argparse.Namespace) -> str:
    """--strategy 优先于 --chunker。"""
    if args.strategy:
        return str(args.strategy).strip().lower()
    return str(args.chunker).strip().lower()


def build_config(args: argparse.Namespace) -> ChunkerConfig:
    """根据 CLI 覆盖项构造 ChunkerConfig。"""
    base = ChunkerConfig()
    size = args.chunk_size if args.chunk_size is not None else base.chunk_size
    overlap = (
        args.chunk_overlap if args.chunk_overlap is not None else base.chunk_overlap
    )
    return ChunkerConfig(chunk_size=size, chunk_overlap=overlap)


def run(argv: list[str] | None = None) -> int:
    """执行批处理索引，返回处理的文档数。"""
    args = parse_args(argv)
    input_dir: Path = args.input_dir
    output_dir: Path = args.output_dir
    strategy_name = resolve_strategy_name(args)

    if not input_dir.is_dir():
        raise FileNotFoundError(
            f"输入目录不存在: {input_dir}；请先运行 scripts/process_documents.py"
        )

    config = build_config(args)
    key = strategy_name.strip().lower().replace("-", "_")
    embed_fn = None
    if key == "semantic":
        api_key = resolve_qwen_api_key()
        if not api_key:
            print(
                "ERROR: semantic strategy 需要 API Key（dashscope.api_key）",
                file=sys.stderr,
            )
            return 1
        runtime = RagRuntimeConfig.from_env()
        embedder = OpenAICompatibleEmbedder(
            api_key=api_key,
            model=runtime.embedding_model,
            dimension=runtime.embedding_dimension,
            base_url=runtime.embedding_base_url,
        )
        embed_fn = _sync_embed_fn(embedder)
    try:
        if key in SELECTABLE_CHUNK_STRATEGIES:
            chunker = select_chunk_strategy(key, config, embed_fn=embed_fn)
        else:
            chunker = create_chunker(strategy_name, config, embed_fn=embed_fn)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    indexer = DocumentChunkIndexer(chunker)

    paths = sorted(input_dir.glob("*.json"))
    if not paths:
        print(f"未找到输入文件: {input_dir}")
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    total_chunks = 0
    for path in paths:
        document = load_clean_document(path)
        try:
            chunks = indexer.index_document(document)
        except NotImplementedError as exc:
            print(f"ERROR: strategy={strategy_name!r}: {exc}", file=sys.stderr)
            return 1
        chunks = stamp_chunk_strategy(chunks, key)
        out_path = output_dir / f"{document.id}_chunks.json"
        save_document_chunks(out_path, chunks)
        total_chunks += len(chunks)
        print(f"OK {document.id} -> {out_path.name} ({len(chunks)} chunks)")

    print(
        f"Done: documents={len(paths)} chunks={total_chunks} "
        f"strategy={strategy_name!r} out={output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
