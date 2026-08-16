"""离线 Chunk 索引编排（Indexing Pipeline）。

Chunker 保持纯算法（CleanDocument -> list[Chunk]）；本模块负责：
依赖注入 Chunker、批处理，以及 CleanDocument / Chunk 的 JSON 读写。

不负责 embedding、向量库入库或在线检索。
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from langgraph_rag.chunking.factory import create_chunker as create_strategy_chunker
from langgraph_rag.retrieval.chunkers.base import BaseChunker, ChunkerConfig
from langgraph_rag.retrieval.schema import Chunk, CleanDocument

# 可扩展注册表：与 chunking.factory 共用策略名
ChunkerFactory = Callable[[ChunkerConfig | None], BaseChunker]

CHUNKER_REGISTRY: dict[str, ChunkerFactory] = {
    "recursive": lambda config: create_strategy_chunker("recursive", config),
    "fixed": lambda config: create_strategy_chunker("fixed", config),
    "markdown": lambda config: create_strategy_chunker("markdown", config),
    "semantic": lambda config: create_strategy_chunker("semantic", config),
    "parent_child": lambda config: create_strategy_chunker("parent_child", config),
}


class DocumentChunkIndexer:
    """文档切块索引器：通过注入 BaseChunker 完成批处理，不写死具体策略。"""

    def __init__(self, chunker: BaseChunker) -> None:
        self._chunker = chunker

    def index_document(self, document: CleanDocument) -> list[Chunk]:
        """对单篇 CleanDocument 切块。"""
        return self._chunker.chunk(document)

    def index_documents(self, documents: list[CleanDocument]) -> list[Chunk]:
        """顺序切块并拼接；各文档内 id / chunk_index 由 chunker 自行决定。"""
        all_chunks: list[Chunk] = []
        for document in documents:
            all_chunks.extend(self.index_document(document))
        return all_chunks


def build_chunker(
    name: str,
    config: ChunkerConfig | None = None,
    *,
    embed_fn: object | None = None,
) -> BaseChunker:
    """按名称从注册表构造 Chunker；未知名称时明确报错。"""
    key = name.strip().lower().replace("-", "_")
    if key == "semantic":
        return create_strategy_chunker("semantic", config, embed_fn=embed_fn)  # type: ignore[arg-type]
    factory = CHUNKER_REGISTRY.get(key)
    if factory is None:
        available = ", ".join(sorted(CHUNKER_REGISTRY)) or "(empty)"
        raise ValueError(f"未知 chunker: {name!r}；可用: {available}")
    return factory(config)


def load_clean_document(path: Path | str) -> CleanDocument:
    """从 processed JSON 加载 CleanDocument（IO 属于 indexing，不属于 chunker）。"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return CleanDocument.model_validate(data)


def save_document_chunks(path: Path | str, chunks: list[Chunk]) -> None:
    """将一篇文档的 Chunk 列表落盘为 JSON 数组。"""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = [c.model_dump(mode="json") for c in chunks]
    out.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_processed_documents(input_dir: Path | str) -> list[CleanDocument]:
    """扫描目录下全部 *.json 并加载为 CleanDocument 列表（按文件名排序）。"""
    root = Path(input_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"输入目录不存在: {root}")
    documents: list[CleanDocument] = []
    for path in sorted(root.glob("*.json")):
        documents.append(load_clean_document(path))
    return documents
