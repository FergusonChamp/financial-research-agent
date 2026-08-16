"""DocumentChunkIndexer 单元测试（用 DummyChunker，不绑定 RecursiveChunker）。"""

from __future__ import annotations

import pytest

from langgraph_rag.retrieval.chunkers.base import BaseChunker
from langgraph_rag.retrieval.indexing import DocumentChunkIndexer, build_chunker
from langgraph_rag.retrieval.schema import (
    CHUNKER_RECURSIVE,
    Chunk,
    CleanDocument,
    DocumentMetadata,
)


def _doc(doc_id: str, content: str = "hello") -> CleanDocument:
    return CleanDocument(
        id=doc_id,
        content=content,
        metadata=DocumentMetadata(
            source=f"{doc_id}.md",
            title=doc_id,
            category="concepts",
            relative_path=f"{doc_id}.md",
        ),
        cleaned=True,
        original_chars=len(content),
    )


class DummyChunker(BaseChunker):
    """测试用注入实现：每篇文档产出一个固定 Chunk。"""

    def chunk(self, document: CleanDocument) -> list[Chunk]:
        content = document.content
        return [
            Chunk(
                id=f"{document.id}::dummy::0",
                document_id=document.id,
                parent_id=None,
                content=content,
                chunk_index=0,
                chunk_size=len(content),
                source_path=document.metadata.relative_path
                or document.metadata.source,
                section_title=document.metadata.title,
                chunker_type="dummy",
                start_char=0,
                end_char=len(content),
                metadata={},
            )
        ]


def test_index_document_returns_chunks() -> None:
    """注入 DummyChunker 后 index_document 应返回 list[Chunk]。"""
    indexer = DocumentChunkIndexer(DummyChunker())
    document = _doc("doc_a", "alpha")
    chunks = indexer.index_document(document)
    assert isinstance(chunks, list)
    assert len(chunks) == 1
    assert isinstance(chunks[0], Chunk)
    assert chunks[0].document_id == "doc_a"
    assert chunks[0].chunker_type == "dummy"
    assert chunks[0].id == "doc_a::dummy::0"


def test_index_documents_batches() -> None:
    """index_documents 应拼接多文档结果。"""
    indexer = DocumentChunkIndexer(DummyChunker())
    docs = [_doc("doc_a"), _doc("doc_b")]
    chunks = indexer.index_documents(docs)
    assert len(chunks) == 2
    assert {c.document_id for c in chunks} == {"doc_a", "doc_b"}
    assert {c.id for c in chunks} == {"doc_a::dummy::0", "doc_b::dummy::0"}


def test_different_chunker_can_be_injected() -> None:
    """换注入的 Chunker 应改变输出特征（不绑定 RecursiveChunker）。"""

    class OtherDummy(BaseChunker):
        def chunk(self, document: CleanDocument) -> list[Chunk]:
            content = "x"
            return [
                Chunk(
                    id=f"{document.id}::other::0",
                    document_id=document.id,
                    content=content,
                    chunk_index=0,
                    chunk_size=1,
                    source_path="x.md",
                    chunker_type="other",
                    start_char=0,
                    end_char=1,
                )
            ]

    chunks = DocumentChunkIndexer(OtherDummy()).index_document(_doc("z"))
    assert chunks[0].chunker_type == "other"
    assert chunks[0].id.endswith("::other::0")


def test_build_chunker_recursive_registry() -> None:
    """注册表应能构造 recursive；未知名称应报错。"""
    chunker = build_chunker("recursive")
    assert chunker is not None
    # 冒烟：空内容不炸
    empty = _doc("empty", "   ")
    assert isinstance(chunker.chunk(empty), list)

    with pytest.raises(ValueError, match="未知 chunker"):
        build_chunker("not-a-real-chunker")


def test_build_chunker_output_uses_recursive_type() -> None:
    """registry 的 recursive 产出 chunker_type 应为 recursive（可选冒烟）。"""
    doc = _doc("smoke", "# Title\n\n" + ("word " * 100))
    chunks = DocumentChunkIndexer(build_chunker("recursive")).index_document(doc)
    assert chunks
    assert all(c.chunker_type == CHUNKER_RECURSIVE for c in chunks)
