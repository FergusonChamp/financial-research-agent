"""金融检索适配层。"""

from financial_agent.retrieval.financial_retriever import (
    FinancialRetriever,
    InMemoryFinancialBackend,
    LangGraphRagBackend,
    hit_to_evidence,
)
from financial_agent.retrieval.rag_integration import (
    build_default_retriever,
    build_inmemory_retriever_for_tests,
)

__all__ = [
    "FinancialRetriever",
    "InMemoryFinancialBackend",
    "LangGraphRagBackend",
    "build_default_retriever",
    "build_inmemory_retriever_for_tests",
    "hit_to_evidence",
]
