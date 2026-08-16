"""Chunk Schema 单元测试（v2 协议，不含 chunker 实现）。"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from langgraph_rag.retrieval.schema import (
    CHUNKER_PARENT_CHILD,
    CHUNKER_RECURSIVE,
    Chunk,
)


def _sample_chunk(**overrides: object) -> Chunk:
    """构造合法 Chunk 样例，允许覆盖字段。"""
    content = "hello chunk"
    data: dict[str, object] = {
        "id": "langgraph_concepts_overview::chunk_001",
        "document_id": "langgraph_concepts_overview",
        "parent_id": None,
        "content": content,
        "chunk_index": 0,
        "chunk_size": len(content),
        "source_path": "concepts/overview.md",
        "section_title": "LangGraph overview",
        "chunker_type": CHUNKER_RECURSIVE,
        "start_char": 0,
        "end_char": len(content),
        "metadata": {},
    }
    data.update(overrides)
    return Chunk.model_validate(data)


def test_create_chunk_ok() -> None:
    """应能正常创建 Chunk，字段值正确。"""
    chunk = _sample_chunk()
    assert chunk.id == "langgraph_concepts_overview::chunk_001"
    assert chunk.document_id == "langgraph_concepts_overview"
    assert chunk.parent_id is None
    assert chunk.content == "hello chunk"
    assert chunk.chunk_index == 0
    assert chunk.chunk_size == len(chunk.content)
    assert chunk.source_path == "concepts/overview.md"
    assert chunk.section_title == "LangGraph overview"
    assert chunk.chunker_type == CHUNKER_RECURSIVE
    assert chunk.start_char == 0
    assert chunk.end_char == 11
    assert chunk.metadata == {}


def test_required_fields_validation() -> None:
    """缺少必填字段时应抛出 ValidationError。"""
    with pytest.raises(ValidationError):
        Chunk.model_validate(
            {
                "document_id": "doc1",
                "content": "x",
                "chunk_index": 0,
                "chunk_size": 1,
                "source_path": "a.md",
                "chunker_type": CHUNKER_RECURSIVE,
            }
        )
    with pytest.raises(ValidationError):
        Chunk.model_validate(
            {
                "id": "doc1::chunk_001",
                "document_id": "doc1",
                "chunk_index": 0,
                "chunk_size": 0,
                "source_path": "a.md",
                "chunker_type": CHUNKER_RECURSIVE,
            }
        )


def test_ids_unique_by_caller() -> None:
    """id 唯一性由调用方保证；不同 id 可并存为多个实例。"""
    a = _sample_chunk(id="doc::chunk_001", chunk_index=0)
    b = _sample_chunk(id="doc::chunk_002", chunk_index=1)
    assert a.id != b.id
    assert {a.id, b.id} == {"doc::chunk_001", "doc::chunk_002"}


def test_json_serialization_roundtrip() -> None:
    """JSON 序列化 / 反序列化应往返一致（含 parent_id / metadata）。"""
    chunk = _sample_chunk(
        parent_id="parent_xxx",
        metadata={"language": "en"},
        chunker_type=CHUNKER_PARENT_CHILD,
    )
    payload = chunk.model_dump(mode="json")
    restored = Chunk.model_validate(payload)
    assert restored == chunk
    assert payload["parent_id"] == "parent_xxx"
    assert payload["metadata"] == {"language": "en"}
    assert isinstance(payload["chunk_index"], int)
    assert payload["chunker_type"] == CHUNKER_PARENT_CHILD


def test_chunk_size_must_match_content_length() -> None:
    """chunk_size 与 len(content) 不一致时应失败。"""
    with pytest.raises(ValidationError):
        _sample_chunk(chunk_size=999)


def test_start_char_cannot_exceed_end_char() -> None:
    """start_char 大于 end_char 时应失败。"""
    with pytest.raises(ValidationError):
        _sample_chunk(start_char=10, end_char=5)


def test_parent_chunk_has_no_parent_id() -> None:
    """父 chunk / 普通 chunk 的 parent_id 应为 None。"""
    parent = _sample_chunk(
        id="doc::parent_001",
        parent_id=None,
        chunker_type=CHUNKER_PARENT_CHILD,
        content="parent body",
        chunk_size=len("parent body"),
        end_char=len("parent body"),
    )
    assert parent.parent_id is None


def test_child_chunk_points_to_parent() -> None:
    """子 chunk 的 parent_id 应指向父 chunk id。"""
    child = _sample_chunk(
        id="doc::child_001",
        parent_id="parent_xxx",
        chunker_type=CHUNKER_PARENT_CHILD,
        content="child body",
        chunk_size=len("child body"),
        end_char=len("child body"),
    )
    assert child.parent_id == "parent_xxx"


def test_metadata_dicts_are_independent() -> None:
    """两个 Chunk 应拥有独立的 metadata 对象，互不影响。"""
    chunk1 = _sample_chunk(id="doc::chunk_001", chunk_index=0)
    chunk2 = _sample_chunk(id="doc::chunk_002", chunk_index=1)
    chunk1.metadata["a"] = 1
    assert "a" not in chunk2.metadata
    assert chunk2.metadata == {}
