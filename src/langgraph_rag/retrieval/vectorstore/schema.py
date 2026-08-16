"""Vector Store 搜索结果 Schema（与具体 DB 解耦）。"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class VectorSearchResult(BaseModel):
    """统一向量检索命中结果；不含 embedding 向量。"""

    chunk_id: str = Field(description="对应 Chunk.id")
    score: float = Field(description="相似度/相关性分数（由底层 DB 定义）")
    content: str | None = Field(default=None, description="chunk 正文（来自 payload）")
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="检索侧附带元数据（如 source_path、section_title）",
    )
