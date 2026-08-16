"""Embedding 抽象接口。

Embedder 只负责 texts -> vectors，不读写文件、不访问向量库。
与 Chunk 解耦：调用方用 chunk.content 取文本，再用 chunk.id 组装 EmbeddingRecord。
async 对齐后续 Qdrant / Agent 异步检索路径。
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class BaseEmbedder(ABC):
    """所有 embedding 实现的统一接口。"""

    @abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]:
        """将文本批量转为向量；输出与输入一一对应。"""
        raise NotImplementedError

    @property
    @abstractmethod
    def dimension(self) -> int:
        """当前模型输出维度。"""
        raise NotImplementedError

    @property
    @abstractmethod
    def model_name(self) -> str:
        """当前 embedding 模型名称。"""
        raise NotImplementedError
