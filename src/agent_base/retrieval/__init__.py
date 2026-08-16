"""面向未来 RAG 的检索接口（接口 + NoOp + Qdrant 实现）。"""

from agent_base.retrieval.base import DocumentHit, NoOpRetriever, Retriever
from agent_base.retrieval.hybrid import HybridRetriever
from agent_base.retrieval.qdrant import QdrantVectorRetriever
from agent_base.retrieval.rerank import NoOpReranker, Reranker
from agent_base.retrieval.types import Chunk, Document, Embedding, Metadata
from agent_base.retrieval.vector import VectorRetriever

__all__ = [
    "Chunk",
    "Document",
    "DocumentHit",
    "Embedding",
    "HybridRetriever",
    "Metadata",
    "NoOpReranker",
    "NoOpRetriever",
    "QdrantVectorRetriever",
    "Reranker",
    "Retriever",
    "VectorRetriever",
]
