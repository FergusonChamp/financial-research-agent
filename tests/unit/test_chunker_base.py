"""BaseChunker 接口单元测试（不含具体切块策略实现）。"""

from __future__ import annotations

import pytest

from langgraph_rag.retrieval.chunkers import BaseChunker, ChunkerConfig
from langgraph_rag.retrieval.schema import (
    CHUNKER_RECURSIVE,
    Chunk,
    CleanDocument,
    DocumentMetadata,
)


def _sample_document() -> CleanDocument:
    """构造最小合法 CleanDocument，供 DummyChunker 使用。"""
    return CleanDocument(
        id="langgraph_concepts_overview",
        content="# Overview\n\nHello world.\n",
        metadata=DocumentMetadata(
            source="concepts/overview.md",
            title="Overview",
            category="concepts",
            relative_path="concepts/overview.md",
        ),
        cleaned=True,
        original_chars=20,
    )


class DummyChunker(BaseChunker):
    """测试用最小实现：返回单个合法 Chunk，验证接口可被继承。"""

    def chunk(self, document: CleanDocument) -> list[Chunk]:
        content = document.content[:20] if document.content else ""
        return [
            Chunk(
                id=f"{document.id}::chunk_001",
                document_id=document.id,
                parent_id=None,
                content=content,
                chunk_index=0,
                chunk_size=len(content),
                source_path=document.metadata.relative_path
                or document.metadata.source,
                section_title=document.metadata.title,
                chunker_type=CHUNKER_RECURSIVE,
                start_char=0,
                end_char=len(content),
                metadata={},
            )
        ]


def test_base_chunker_cannot_instantiate() -> None:
    """抽象类不应被直接实例化。"""
    with pytest.raises(TypeError):
        BaseChunker()  # type: ignore[abstract]


def test_dummy_chunker_returns_list() -> None:
    """子类实现 chunk 后应可调用，并返回 list。"""
    document = _sample_document()
    assert isinstance(document, CleanDocument)
    chunker = DummyChunker()
    result = chunker.chunk(document)
    assert isinstance(result, list)


def test_dummy_chunker_output_are_chunks() -> None:
    """输出元素应为 Chunk，且绑定到输入文档 id。"""
    document = _sample_document()
    result = DummyChunker().chunk(document)
    assert len(result) == 1
    assert isinstance(result[0], Chunk)
    assert result[0].document_id == document.id


def test_chunker_config_defaults() -> None:
    """轻量配置应提供默认 chunk_size / overlap，且不强制绑定 BaseChunker。"""
    cfg = ChunkerConfig()
    assert cfg.chunk_size == 500
    assert cfg.chunk_overlap == 50
