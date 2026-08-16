"""Parent-Child 切块：大 parent + 小 child（仅索引 child）。"""

from __future__ import annotations

from langgraph_rag.chunking.base import ChunkerConfig, ChunkingStrategy
from langgraph_rag.retrieval.schema import CHUNKER_PARENT_CHILD, Chunk, CleanDocument


class ParentChildChunkingStrategy(ChunkingStrategy):
    """parent 大块 → child 小块检索；child.metadata['parent_content'] 供 expand。"""

    def __init__(self, config: ChunkerConfig | None = None) -> None:
        self._config = config or ChunkerConfig()
        parent = self._config.parent_size
        child = self._config.child_size
        overlap = self._config.child_overlap
        if parent <= 0 or child <= 0:
            raise ValueError("parent_size / child_size 必须为正整数")
        if child > parent:
            raise ValueError("child_size 不能大于 parent_size")
        if not (0 <= overlap < child):
            raise ValueError("child_overlap 须满足 0 <= overlap < child_size")

    def chunk(self, document: CleanDocument) -> list[Chunk]:
        text = document.content or ""
        if not text.strip():
            return []

        source_path = document.metadata.relative_path or document.metadata.source
        parent_size = self._config.parent_size
        child_size = self._config.child_size
        child_overlap = self._config.child_overlap
        child_step = child_size - child_overlap

        children: list[Chunk] = []
        child_index = 0
        parent_index = 0
        n = len(text)
        p_start = 0
        while p_start < n:
            p_end = min(p_start + parent_size, n)
            parent_content = text[p_start:p_end]
            if not parent_content.strip():
                if p_end >= n:
                    break
                p_start = p_end
                continue
            parent_id = f"{document.id}::parent::{parent_index:03d}"
            c_start = 0
            parent_len = len(parent_content)
            while c_start < parent_len:
                c_end = min(c_start + child_size, parent_len)
                content = parent_content[c_start:c_end]
                if content.strip():
                    abs_start = p_start + c_start
                    abs_end = p_start + c_end
                    children.append(
                        Chunk(
                            id=f"{document.id}::child::{child_index:03d}",
                            document_id=document.id,
                            parent_id=parent_id,
                            content=content,
                            chunk_index=child_index,
                            chunk_size=len(content),
                            source_path=source_path,
                            section_title=document.metadata.title or None,
                            chunker_type=CHUNKER_PARENT_CHILD,
                            start_char=abs_start,
                            end_char=abs_end,
                            metadata={
                                "parent_content": parent_content,
                                "parent_id": parent_id,
                            },
                        )
                    )
                    child_index += 1
                if c_end >= parent_len:
                    break
                c_start += child_step
            parent_index += 1
            if p_end >= n:
                break
            # parent 无 overlap，顺序推进
            p_start = p_end
        return children
