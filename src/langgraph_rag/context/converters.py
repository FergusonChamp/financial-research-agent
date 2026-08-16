"""检索结果 → ContextItem 的轻量映射（业务侧 utility）。

不调用 ContextBuilder / Retriever；不引入 pipeline 层。
"""

from __future__ import annotations

from agent_base.context import ContextItem, ContextItemType
from langgraph_rag.retrieval.vectorstore.schema import VectorSearchResult


def vector_results_to_context_items(
    results: list[VectorSearchResult],
    *,
    expand_parent_context: bool = False,
) -> list[ContextItem]:
    """将已排序的 VectorSearchResult 转为 ContextItem(type=retrieval)。

    priority = 100 - index（信任 vector store 排序，不做 score 重排）。
    content 为 None 或仅空白时跳过该项。
    expand_parent_context=True 时优先使用 metadata.parent_content。
    """
    items: list[ContextItem] = []
    for index, result in enumerate(results):
        content = result.content
        meta = dict(result.metadata or {})
        if expand_parent_context:
            parent = meta.get("parent_content")
            if isinstance(parent, str) and parent.strip():
                content = parent
        if content is None or not str(content).strip():
            continue
        metadata = {
            **meta,
            "score": result.score,
            "chunk_id": result.chunk_id,
        }
        items.append(
            ContextItem(
                id=result.chunk_id,
                type=ContextItemType.RETRIEVAL,
                content=str(content),
                priority=100 - index,
                metadata=metadata,
            )
        )
    return items
