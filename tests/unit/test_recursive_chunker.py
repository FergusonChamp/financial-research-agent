"""RecursiveChunker 单元测试。"""

from __future__ import annotations

from langgraph_rag.retrieval.chunkers import ChunkerConfig, RecursiveChunker
from langgraph_rag.retrieval.schema import CleanDocument, DocumentMetadata


def _doc(content: str, *, doc_id: str = "doc_demo") -> CleanDocument:
    return CleanDocument(
        id=doc_id,
        content=content,
        metadata=DocumentMetadata(
            source="concepts/sample.md",
            title="Sample",
            category="concepts",
            relative_path="concepts/sample.md",
        ),
        cleaned=True,
        original_chars=len(content),
    )


def test_basic_chunking_produces_multiple_chunks() -> None:
    """约 1000 字符、chunk_size=200 时应返回多个 Chunk。"""
    content = ("LangGraph persistence layer. " * 40).strip()
    assert len(content) >= 1000
    chunks = RecursiveChunker(ChunkerConfig(chunk_size=200, chunk_overlap=20)).chunk(
        _doc(content)
    )
    assert len(chunks) > 1


def test_chunk_fields_are_correct() -> None:
    """document_id / chunker_type / chunk_size / id 唯一性应正确。"""
    content = ("alpha beta gamma. " * 80).strip()
    document = _doc(content, doc_id="abc")
    chunks = RecursiveChunker(ChunkerConfig(chunk_size=120, chunk_overlap=10)).chunk(
        document
    )
    assert chunks
    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids))
    for i, chunk in enumerate(chunks):
        assert chunk.document_id == document.id
        assert chunk.chunker_type == "recursive"
        assert chunk.chunk_size == len(chunk.content)
        assert chunk.id == f"abc::recursive::{i}"
        assert chunk.chunk_index == i
        assert chunk.parent_id is None
        assert chunk.source_path == "concepts/sample.md"


def test_overlap_creates_shared_substring() -> None:
    """相邻 chunk 在 overlap>0 时应存在重复文本。"""
    # 用连续字母便于定位重叠
    content = "".join(chr(ord("a") + (i % 26)) for i in range(600))
    chunks = RecursiveChunker(ChunkerConfig(chunk_size=100, chunk_overlap=30)).chunk(
        _doc(content)
    )
    assert len(chunks) >= 2
    left, right = chunks[0], chunks[1]
    #  overlapping region from left tail should appear in right
    assert left.content[-20:] in right.content or any(
        left.content[i : i + 15] in right.content
        for i in range(len(left.content) - 15)
    )


def test_markdown_section_title_preserved() -> None:
    """应保留 Markdown 标题作为 section_title。"""
    content = (
        "# Persistence\n\n"
        "LangGraph persistence allows agents to keep state across runs.\n\n"
        "## Checkpoint\n\n"
        "Checkpoint stores graph state at each step for resume.\n"
    )
    chunks = RecursiveChunker(ChunkerConfig(chunk_size=500, chunk_overlap=0)).chunk(
        _doc(content)
    )
    titles = {c.section_title for c in chunks}
    assert "Persistence" in titles
    persistence_chunks = [c for c in chunks if c.section_title == "Persistence"]
    assert persistence_chunks
    assert "allows agents" in persistence_chunks[0].content


def test_char_offsets_match_document_slice() -> None:
    """start_char/end_char 必填，且与 document.content 切片一致。"""
    content = (
        "# Persistence\n\n"
        + ("State is saved. " * 40)
        + "\n\n## Checkpoint\n\n"
        + ("Resume later. " * 40)
    )
    document = _doc(content)
    chunks = RecursiveChunker(ChunkerConfig(chunk_size=80, chunk_overlap=10)).chunk(
        document
    )
    assert chunks
    for chunk in chunks:
        assert chunk.start_char is not None
        assert chunk.end_char is not None
        assert chunk.start_char < chunk.end_char
        assert document.content[chunk.start_char : chunk.end_char] == chunk.content
