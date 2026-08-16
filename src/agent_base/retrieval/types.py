"""检索领域数据类型（文档 / 分块 / 向量）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Metadata:
    """检索元数据约定字段 + 扩展。"""

    source: str | None = None
    tenant_id: str | None = None
    tags: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"tags": list(self.tags), "extra": dict(self.extra)}
        if self.source is not None:
            data["source"] = self.source
        if self.tenant_id is not None:
            data["tenant_id"] = self.tenant_id
        return data


@dataclass
class Document:
    """原始文档。"""

    id: str
    content: str
    metadata: Metadata = field(default_factory=Metadata)


@dataclass
class Chunk:
    """文档分块（切块流水线由业务侧实现）。"""

    id: str
    document_id: str
    content: str
    metadata: Metadata = field(default_factory=Metadata)
    index: int = 0


@dataclass
class Embedding:
    """向量表示。"""

    vector: list[float]
    model: str = ""
    dimensions: int = 0

    def __post_init__(self) -> None:
        if not self.dimensions:
            self.dimensions = len(self.vector)
