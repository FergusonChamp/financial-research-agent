"""检索结果 → ContextItem 转换测试。"""

from __future__ import annotations

from agent_base.context import ContextBuilder, ContextItemType
from langgraph_rag.context import vector_results_to_context_items
from langgraph_rag.retrieval.vectorstore.schema import VectorSearchResult


def test_empty_results() -> None:
    assert vector_results_to_context_items([]) == []


def test_single_result() -> None:
    results = [
        VectorSearchResult(
            chunk_id="c1",
            score=0.92,
            content="LangGraph supports persistence...",
            metadata={"source_path": "docs/a.md"},
        )
    ]
    items = vector_results_to_context_items(results)
    assert len(items) == 1
    item = items[0]
    assert item.id == "c1"
    assert item.type == ContextItemType.RETRIEVAL
    assert item.content == "LangGraph supports persistence..."
    assert item.priority == 100
    assert item.metadata["score"] == 0.92
    assert item.metadata["chunk_id"] == "c1"
    assert item.metadata["source_path"] == "docs/a.md"


def test_multiple_results_priority_decreases() -> None:
    results = [
        VectorSearchResult(chunk_id="a", score=0.9, content="one"),
        VectorSearchResult(chunk_id="b", score=0.8, content="two"),
        VectorSearchResult(chunk_id="c", score=0.7, content="three"),
    ]
    items = vector_results_to_context_items(results)
    assert [it.id for it in items] == ["a", "b", "c"]
    assert [it.priority for it in items] == [100, 99, 98]
    assert len({it.id for it in items}) == 3


def test_skips_none_and_blank_content() -> None:
    results = [
        VectorSearchResult(chunk_id="skip-none", score=0.9, content=None),
        VectorSearchResult(chunk_id="skip-blank", score=0.8, content="   "),
        VectorSearchResult(chunk_id="keep", score=0.7, content="ok"),
    ]
    items = vector_results_to_context_items(results)
    assert len(items) == 1
    assert items[0].id == "keep"
    # priority 按输入列表 index：keep 为 index=2 → 98
    assert items[0].priority == 98


def test_builder_accepts_converted_items() -> None:
    results = [
        VectorSearchResult(chunk_id="c1", score=0.91, content="chunk body"),
    ]
    items = vector_results_to_context_items(results)
    messages = ContextBuilder().build(items)
    assert messages == [
        {"role": "system", "content": "[retrieval]\nchunk body"},
    ]
