"""兼容层：RetrievalStrategy 已迁至 retrieval.strategies。"""

from langgraph_rag.retrieval.strategies import (
    DenseVectorRetrievalStrategy,
    RetrievalStrategy,
)

__all__ = [
    "DenseVectorRetrievalStrategy",
    "RetrievalStrategy",
]
