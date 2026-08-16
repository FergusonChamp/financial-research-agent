"""知识库文档 / 分块 Schema（Pydantic v2）。

与 agent_base.retrieval.types 中的 dataclass 隔离，仅供业务侧解析/清洗/切块协议使用。
本模块不含 embedding、检索分数等后续阶段字段。
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Self

from pydantic import BaseModel, Field, model_validator

# ---------------------------------------------------------------------------
# chunker_type 约定取值（自由字符串，便于实验扩展；非强制枚举）
# sliding window 视为 overlap 参数，不是独立 chunker，故不设常量。
# ---------------------------------------------------------------------------
CHUNKER_RECURSIVE = "recursive"
CHUNKER_SEMANTIC = "semantic"
CHUNKER_PARENT_CHILD = "parent_child"
CHUNKER_FIXED = "fixed"
CHUNKER_MARKDOWN = "markdown"


class DocumentMetadata(BaseModel):
    """文档元数据。"""

    source: str
    title: str
    category: str
    created_time: datetime | None = None
    relative_path: str | None = None
    priority: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class Document(BaseModel):
    """原始文档（清洗前）。"""

    id: str
    content: str
    metadata: DocumentMetadata


class CleanDocument(Document):
    """清洗后的文档。"""

    cleaned: bool = True
    original_chars: int | None = None


class Chunk(BaseModel):
    """RAG chunk 数据协议。

    用于描述经过 chunking 后的知识片段。
    不包含 embedding 和 retrieval 信息。

    支持普通 chunk、父子 chunk（parent_id）以及实验扩展 metadata。
    全局 id 唯一性与 parent 存在性由切块调用方保证，本模型不做持久化校验。
    """

    id: str = Field(
        description="chunk 稳定唯一标识，由 chunker 生成，建议形如 {document_id}::chunk_001",
    )
    document_id: str = Field(description="所属 Document / CleanDocument 的 id")
    parent_id: str | None = Field(
        default=None,
        description=(
            "父 chunk id；普通/父 chunk 为 None；子 chunk 指向 parent_chunk.id。"
            "Schema 不校验父节点是否存在。"
        ),
    )
    content: str = Field(description="chunk 正文内容")
    chunk_index: int = Field(ge=0, description="当前文档内的顺序下标，从 0 起")
    chunk_size: int = Field(ge=0, description="字符长度，必须等于 len(content)")
    source_path: str = Field(description="原始知识库相对路径，如 concepts/overview.md")
    section_title: str | None = Field(
        default=None,
        description="所属 Markdown 章节标题，便于定位与分析",
    )
    chunker_type: str = Field(
        description=(
            "切块策略标识，约定取值见 CHUNKER_* 常量："
            "recursive / semantic / parent_child"
        ),
    )
    start_char: int | None = Field(
        default=None,
        ge=0,
        description="在原文（通常为清洗后正文）中的起始字符偏移，可选",
    )
    end_char: int | None = Field(
        default=None,
        ge=0,
        description="在原文中的结束字符偏移（不含或含由调用方约定），可选",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="实验扩展字段（如 language / version / tags），默认空",
    )

    @model_validator(mode="after")
    def _validate_size_and_span(self) -> Self:
        """校验 chunk_size 与字符跨度一致性。"""
        if self.chunk_size != len(self.content):
            raise ValueError(
                f"chunk_size ({self.chunk_size}) 必须等于 len(content) "
                f"({len(self.content)})"
            )
        if self.start_char is not None and self.end_char is not None:
            if self.start_char > self.end_char:
                raise ValueError(
                    f"start_char ({self.start_char}) 不能大于 end_char ({self.end_char})"
                )
        return self
