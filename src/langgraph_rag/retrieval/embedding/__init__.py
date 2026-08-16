"""Embedding 层：抽象接口、记录 Schema、Fake 与 OpenAI 兼容实现。"""

from langgraph_rag.retrieval.embedding.base import BaseEmbedder
from langgraph_rag.retrieval.embedding.fake import FakeEmbedder
from langgraph_rag.retrieval.embedding.openai_compatible import OpenAICompatibleEmbedder
from langgraph_rag.retrieval.embedding.schema import EmbeddingRecord

__all__ = [
    "BaseEmbedder",
    "EmbeddingRecord",
    "FakeEmbedder",
    "OpenAICompatibleEmbedder",
]
