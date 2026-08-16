"""Chunking Strategy Framework 单元测试。"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from langgraph_rag.chunking import (
    FixedSizeChunkingStrategy,
    MarkdownHeaderChunkingStrategy,
    RecursiveChunkingStrategy,
    SemanticChunkingStrategy,
    create_chunker,
)
from langgraph_rag.chunking.base import ChunkerConfig
from langgraph_rag.retrieval.chunkers.recursive import RecursiveChunker
from langgraph_rag.retrieval.schema import (
    CHUNKER_FIXED,
    CHUNKER_MARKDOWN,
    CleanDocument,
    DocumentMetadata,
)


def _doc(content: str, doc_id: str = "doc1") -> CleanDocument:
    return CleanDocument(
        id=doc_id,
        content=content,
        metadata=DocumentMetadata(
            source="kb/sample.md",
            title="Sample",
            category="concepts",
            created_time=datetime.now(timezone.utc),
            relative_path="concepts/sample.md",
        ),
    )


def test_factory_creates_all_strategies() -> None:
    for name in ("recursive", "fixed", "markdown", "semantic", "parent_child"):
        chunker = create_chunker(name)
        assert chunker is not None
    with pytest.raises(ValueError, match="未知"):
        create_chunker("unknown")


def test_recursive_compatible_with_legacy() -> None:
    text = "# Title\n\nHello world paragraph.\n\n## Sub\n\nMore text here."
    doc = _doc(text)
    cfg = ChunkerConfig(chunk_size=80, chunk_overlap=10)
    legacy = RecursiveChunker(cfg).chunk(doc)
    wrapped = RecursiveChunkingStrategy(cfg).chunk(doc)
    assert [c.model_dump() for c in legacy] == [c.model_dump() for c in wrapped]


def test_fixed_chunk_overlap() -> None:
    # 20 chars, size=10, overlap=2 → step=8
    text = "abcdefghijklmnopqrst"
    doc = _doc(text)
    chunks = FixedSizeChunkingStrategy(
        ChunkerConfig(chunk_size=10, chunk_overlap=2)
    ).chunk(doc)
    assert len(chunks) >= 2
    assert chunks[0].content == "abcdefghij"
    assert chunks[0].chunker_type == CHUNKER_FIXED
    assert chunks[0].source_path == "concepts/sample.md"
    # second window starts at index 8
    assert chunks[1].content.startswith("ij")
    assert chunks[0].id.startswith("doc1::fixed::")


def test_markdown_header_metadata() -> None:
    text = (
        "# LangGraph\n\nIntro text.\n\n"
        "## checkpoint\n\nCheckpoint details.\n\n"
        "### nested\n\nNested body."
    )
    doc = _doc(text)
    chunks = MarkdownHeaderChunkingStrategy(
        ChunkerConfig(chunk_size=2000, chunk_overlap=50)
    ).chunk(doc)
    assert len(chunks) >= 2
    assert chunks[0].chunker_type == CHUNKER_MARKDOWN
    # find checkpoint section
    ck = next(c for c in chunks if c.section_title == "checkpoint")
    assert ck.metadata.get("header_path") == ["LangGraph", "checkpoint"]
    nested = next(c for c in chunks if c.section_title == "nested")
    assert nested.metadata.get("header_path") == [
        "LangGraph",
        "checkpoint",
        "nested",
    ]


def test_split_sentences_hard_splits_overlong() -> None:
    from langgraph_rag.chunking.semantic import split_sentences

    blob = "x" * 9000
    parts = split_sentences(blob, max_chars=4000)
    assert len(parts) == 3
    assert all(len(p) <= 4000 for p in parts)


def test_semantic_requires_embed_fn() -> None:
    with pytest.raises(ValueError, match="embed_fn"):
        SemanticChunkingStrategy().chunk(_doc("Hello world. Another sentence."))


def test_semantic_splits_on_similarity_drop() -> None:
    # 前两句相似、第三句不同 → 两段
    def embed_fn(texts: list[str]) -> list[list[float]]:
        mapping = {
            "A stays topic.": [1.0, 0.0],
            "A continues topic.": [0.99, 0.01],
            "Z totally different.": [0.0, 1.0],
        }
        return [mapping[t] for t in texts]

    text = "A stays topic. A continues topic. Z totally different."
    chunks = SemanticChunkingStrategy(
        ChunkerConfig(semantic_threshold=0.5, chunk_size_limit=2000),
        embed_fn=embed_fn,
    ).chunk(_doc(text))
    assert len(chunks) >= 2
    assert chunks[0].chunker_type == "semantic"
    assert "A stays" in chunks[0].content


def test_parent_child_links() -> None:
    from langgraph_rag.chunking import ParentChildChunkingStrategy

    text = "x" * 1200
    chunks = ParentChildChunkingStrategy(
        ChunkerConfig(parent_size=500, child_size=200, child_overlap=20)
    ).chunk(_doc(text))
    assert len(chunks) >= 2
    assert all(c.parent_id for c in chunks)
    assert all(c.metadata.get("parent_content") for c in chunks)
    assert chunks[0].chunker_type == "parent_child"
