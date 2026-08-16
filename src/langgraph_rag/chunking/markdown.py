"""按 Markdown 标题（# / ## / ###）切分。"""

from __future__ import annotations

import re

from langgraph_rag.chunking.base import ChunkerConfig, ChunkingStrategy
from langgraph_rag.retrieval.schema import CHUNKER_MARKDOWN, Chunk, CleanDocument

_HEADER_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$", re.MULTILINE)


class MarkdownHeaderChunkingStrategy(ChunkingStrategy):
    """按标题层级切块；metadata.header_path 记录标题栈。"""

    def __init__(self, config: ChunkerConfig | None = None) -> None:
        self._config = config or ChunkerConfig()
        if self._config.chunk_size <= 0:
            raise ValueError("chunk_size 必须为正整数")
        if not (0 <= self._config.chunk_overlap < self._config.chunk_size):
            raise ValueError("chunk_overlap 须满足 0 <= overlap < chunk_size")

    def chunk(self, document: CleanDocument) -> list[Chunk]:
        text = document.content or ""
        if not text.strip():
            return []

        source_path = document.metadata.relative_path or document.metadata.source
        sections = self._split_by_headers(text)
        if not sections:
            sections = [([], None, 0, text)]

        chunks: list[Chunk] = []
        index = 0
        for header_path, section_title, block_start, body in sections:
            if not body.strip():
                continue
            for content, local_start, local_end in self._maybe_split(body):
                if not content.strip():
                    continue
                chunks.append(
                    Chunk(
                        id=f"{document.id}::markdown::{index:03d}",
                        document_id=document.id,
                        content=content,
                        chunk_index=index,
                        chunk_size=len(content),
                        source_path=source_path,
                        section_title=section_title,
                        chunker_type=CHUNKER_MARKDOWN,
                        start_char=block_start + local_start,
                        end_char=block_start + local_end,
                        metadata={"header_path": list(header_path)},
                    )
                )
                index += 1
        return chunks

    def _split_by_headers(
        self, text: str
    ) -> list[tuple[list[str], str | None, int, str]]:
        """返回 (header_path, section_title, body_start, body)。"""
        matches = list(_HEADER_RE.finditer(text))
        if not matches:
            return []

        stack: list[tuple[int, str]] = []  # (level, title)
        sections: list[tuple[list[str], str | None, int, str]] = []

        # 前言（首个标题前）
        first = matches[0]
        if first.start() > 0 and text[: first.start()].strip():
            sections.append(([], None, 0, text[: first.start()]))

        for i, match in enumerate(matches):
            level = len(match.group(1))
            title = match.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            header_path = [t for _, t in stack]
            body_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            # 包含当前标题行，便于上下文
            block_start = match.start()
            body = text[block_start:body_end]
            sections.append((header_path, title, block_start, body))
        return sections

    def _maybe_split(self, body: str) -> list[tuple[str, int, int]]:
        """超长块按 fixed 窗口二次切分。"""
        size = self._config.chunk_size
        if len(body) <= size:
            return [(body, 0, len(body))]

        overlap = self._config.chunk_overlap
        step = size - overlap
        spans: list[tuple[str, int, int]] = []
        start = 0
        n = len(body)
        while start < n:
            end = min(start + size, n)
            spans.append((body[start:end], start, end))
            if end >= n:
                break
            start += step
        return spans
