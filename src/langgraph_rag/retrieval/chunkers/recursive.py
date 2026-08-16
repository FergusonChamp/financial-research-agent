"""RecursiveChunker：基于 Markdown 分节的轻量递归切块（baseline）。

先解析标题以保留知识结构，再在节内按段落→换行→句子→字符递归切分，
并用 overlap 减轻窗口边界处的上下文断裂。不依赖 LangChain TextSplitter。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from langgraph_rag.retrieval.chunkers.base import BaseChunker, ChunkerConfig
from langgraph_rag.retrieval.schema import CHUNKER_RECURSIVE, Chunk, CleanDocument

# Markdown 一级到三级标题（行首）
_HEADER_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$", re.MULTILINE)

# 递归切分分隔符优先级：尽量在自然语义边界断开
_SEPARATORS: tuple[str, ...] = (
    "\n\n",
    "\n",
    ". ",
    "。",
    "! ",
    "? ",
    "；",
    "; ",
    ", ",
    "，",
    " ",
)


@dataclass(frozen=True)
class _Section:
    """文档中的一个 Markdown 章节切片。"""

    title: str | None
    body_start: int
    body: str


@dataclass(frozen=True)
class _TextSpan:
    """节内文本片段，偏移相对节正文 [local_start, local_end)。"""

    text: str
    local_start: int
    local_end: int


class RecursiveChunker(BaseChunker):
    """递归字符切块策略（实验 baseline）。

    使用 ChunkerConfig 控制 chunk_size / chunk_overlap；
    Semantic / Parent-Child 等另立实现，不在此混入。
    """

    def __init__(self, config: ChunkerConfig | None = None) -> None:
        self._config = config or ChunkerConfig()
        if self._config.chunk_size <= 0:
            raise ValueError("chunk_size 必须为正整数")
        if not (0 <= self._config.chunk_overlap < self._config.chunk_size):
            raise ValueError("chunk_overlap 须满足 0 <= overlap < chunk_size")

    def chunk(self, document: CleanDocument) -> list[Chunk]:
        """将 CleanDocument 切为带来源定位的 Chunk 列表。"""
        text = document.content or ""
        if not text.strip():
            return []

        source_path = document.metadata.relative_path or document.metadata.source
        fallback_title = document.metadata.title or None
        sections = self._parse_sections(text, fallback_title=fallback_title)

        chunks: list[Chunk] = []
        index = 0
        for section in sections:
            if not section.body.strip():
                continue
            for span in self._split_text(section.body):
                if not span.text:
                    continue
                start_char = section.body_start + span.local_start
                end_char = section.body_start + span.local_end
                chunks.append(
                    self._create_chunk(
                        document=document,
                        content=span.text,
                        index=index,
                        source_path=source_path,
                        section_title=section.title,
                        start_char=start_char,
                        end_char=end_char,
                    )
                )
                index += 1
        return chunks

    def _parse_sections(
        self,
        text: str,
        *,
        fallback_title: str | None,
    ) -> list[_Section]:
        """按 # / ## / ### 切分章节，保留标题以免 chunk 脱离知识结构。"""
        matches = list(_HEADER_RE.finditer(text))
        if not matches:
            return [_Section(title=fallback_title, body_start=0, body=text)]

        sections: list[_Section] = []
        first = matches[0]
        if first.start() > 0:
            preface = text[: first.start()]
            if preface.strip():
                sections.append(
                    _Section(title=fallback_title, body_start=0, body=preface)
                )

        for i, match in enumerate(matches):
            title = match.group(2).strip()
            body_start = match.end()
            if body_start < len(text) and text[body_start] == "\n":
                body_start += 1
            body_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            sections.append(
                _Section(
                    title=title,
                    body_start=body_start,
                    body=text[body_start:body_end],
                )
            )
        return sections

    def _split_text(self, text: str) -> list[_TextSpan]:
        """对节正文递归切分，再按 overlap 生成滑动窗口。"""
        size = self._config.chunk_size
        overlap = self._config.chunk_overlap

        # 无 overlap：按语义边界打包到 chunk_size
        packed = self._pack_by_separators(text, size)
        if overlap <= 0:
            return packed

        # 有 overlap：在全文上滑动窗口，终点尽量落在已识别的良好边界附近
        good_ends = sorted({span.local_end for span in packed} | {len(text)})
        return self._sliding_windows(text, size, overlap, good_ends)

    def _pack_by_separators(self, text: str, size: int) -> list[_TextSpan]:
        """用递归分隔符把文本切成单元，再合并到不超过 size 的块（无 overlap）。"""
        units = self._split_to_units(text, list(_SEPARATORS))
        if not units:
            return []

        spans: list[_TextSpan] = []
        buf: list[str] = []
        buf_start = 0
        cursor = 0

        for unit in units:
            unit_start = text.find(unit, cursor)
            if unit_start < 0:
                unit_start = cursor
            unit_end = unit_start + len(unit)

            candidate = "".join(buf) + unit
            if buf and len(candidate) > size:
                joined = "".join(buf)
                spans.append(
                    _TextSpan(
                        text=joined,
                        local_start=buf_start,
                        local_end=buf_start + len(joined),
                    )
                )
                buf = []
            if not buf:
                buf_start = unit_start
            buf.append(unit)
            cursor = unit_end

            if len("".join(buf)) >= size:
                joined = "".join(buf)
                spans.append(
                    _TextSpan(
                        text=joined,
                        local_start=buf_start,
                        local_end=buf_start + len(joined),
                    )
                )
                buf = []

        if buf:
            joined = "".join(buf)
            spans.append(
                _TextSpan(
                    text=joined,
                    local_start=buf_start,
                    local_end=buf_start + len(joined),
                )
            )
        return spans

    def _split_to_units(self, text: str, separators: list[str]) -> list[str]:
        """递归按分隔符拆成尽量小的语义单元；过长则继续用更细分隔符或硬切。"""
        size = self._config.chunk_size
        if len(text) <= size:
            return [text] if text else []

        if not separators:
            return [text[i : i + size] for i in range(0, len(text), size)]

        sep = separators[0]
        rest = separators[1:]
        parts = text.split(sep)
        units: list[str] = []
        for i, part in enumerate(parts):
            piece = part if i == len(parts) - 1 else part + sep
            if not piece:
                continue
            if len(piece) <= size:
                units.append(piece)
            else:
                units.extend(self._split_to_units(piece, rest))
        return units

    def _sliding_windows(
        self,
        text: str,
        size: int,
        overlap: int,
        good_ends: list[int],
    ) -> list[_TextSpan]:
        """滑动窗口切分；窗口终点优先对齐良好边界，保证相邻块有 overlap 重叠。"""
        n = len(text)
        if n == 0:
            return []

        spans: list[_TextSpan] = []
        start = 0
        while start < n:
            ideal_end = min(start + size, n)
            end = ideal_end
            if ideal_end < n:
                # 在 (start, ideal_end] 内找最靠近 ideal_end 的良好边界
                candidates = [e for e in good_ends if start < e <= ideal_end]
                if candidates:
                    end = max(candidates)
                # 若边界太靠前导致窗口过短，仍用 ideal_end
                if end - start < max(size // 4, 1):
                    end = ideal_end

            spans.append(
                _TextSpan(text=text[start:end], local_start=start, local_end=end)
            )
            if end >= n:
                break
            next_start = end - overlap
            if next_start <= start:
                next_start = start + 1
            start = next_start
        return spans

    def _create_chunk(
        self,
        *,
        document: CleanDocument,
        content: str,
        index: int,
        source_path: str,
        section_title: str | None,
        start_char: int,
        end_char: int,
    ) -> Chunk:
        """组装 Chunk；保存字符位置便于后续 debug 检索问题。"""
        return Chunk(
            id=f"{document.id}::recursive::{index}",
            document_id=document.id,
            parent_id=None,
            content=content,
            chunk_index=index,
            chunk_size=len(content),
            source_path=source_path,
            section_title=section_title,
            chunker_type=CHUNKER_RECURSIVE,
            start_char=start_char,
            end_char=end_char,
            metadata={},
        )
