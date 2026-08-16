"""Embedding 索引资产 Schema。

通过 chunk_id 字符串依附 Chunk，不 import retrieval.schema.Chunk，
避免循环依赖，也不把正文/metadata 复制进向量记录。
"""

from __future__ import annotations

from typing import Self

from pydantic import BaseModel, Field, model_validator


class EmbeddingRecord(BaseModel):
    """索引侧向量记录；逻辑上依附 Chunk，物理上仅保存 chunk_id。"""

    chunk_id: str = Field(description="对应 Chunk.id，不内嵌正文")
    vector: list[float] = Field(description="稠密向量")
    model_name: str = Field(description="产出该向量的 embedding 模型名")
    dimension: int = Field(gt=0, description="向量维度，必须等于 len(vector)")

    @model_validator(mode="after")
    def _validate_dimension(self) -> Self:
        """保证 dimension 与向量长度一致，避免静默错维。"""
        if self.dimension != len(self.vector):
            raise ValueError(
                f"dimension ({self.dimension}) 必须等于 len(vector) "
                f"({len(self.vector)})"
            )
        return self
