"""从 data/chunks JSON 加载 Chunk 列表。"""

from __future__ import annotations

import json
from pathlib import Path

from langgraph_rag.retrieval.schema import Chunk


def load_chunks_json(path: Path | str) -> list[Chunk]:
    """读取单个 *_chunks.json（JSON 数组）为 Chunk 列表。"""
    file_path = Path(path)
    raw = json.loads(file_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"期望 JSON 数组: {file_path}")
    return [Chunk.model_validate(item) for item in raw]


def load_chunks_dir(
    directory: Path | str,
    *,
    pattern: str = "*_chunks.json",
) -> tuple[list[Chunk], int]:
    """扫描目录下匹配文件，按文件名排序后拼接 Chunk。

    返回 (chunks, document_file_count)。
    """
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"输入目录不存在: {root}")

    files = sorted(root.glob(pattern))
    chunks: list[Chunk] = []
    for path in files:
        chunks.extend(load_chunks_json(path))
    return chunks, len(files)
