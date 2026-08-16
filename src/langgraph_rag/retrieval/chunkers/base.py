"""切块策略抽象层。

所有 Chunk Strategy（Recursive / Semantic / Parent-Child 等）统一继承 BaseChunker，
保证输入 CleanDocument、输出 list[Chunk]，便于后续公平对比与 Evaluation。

本模块只定义接口与轻量配置，不实现具体切块算法，也不负责 embedding / 持久化 / 检索。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from langgraph_rag.retrieval.schema import Chunk, CleanDocument


@dataclass(frozen=True)
class ChunkerConfig:
    """通用切块尺寸参数（可选）。

    Recursive / Parent-Child / Semantic 按需使用；故意不包含向量库字段。
    """

    chunk_size: int = 500
    chunk_overlap: int = 50
    semantic_threshold: float = 0.8
    chunk_size_limit: int = 1200
    parent_size: int = 2000
    child_size: int = 500
    child_overlap: int = 50


class BaseChunker(ABC):
    """切块策略统一接口。

    所有切块策略统一继承该接口，方便后续比较不同 chunk 算法效果。
    子类只实现 chunk()，不要在此层耦合向量化或入库逻辑。
    """

    @abstractmethod
    def chunk(self, document: CleanDocument) -> list[Chunk]:
        """将 CleanDocument 转换为 Chunk 列表。

        不负责：
        - embedding
        - persistence
        - retrieval
        """
        raise NotImplementedError
