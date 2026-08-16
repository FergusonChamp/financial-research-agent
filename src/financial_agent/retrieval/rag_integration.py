"""金融检索组装入口。

生产默认：`ashare_runtime`（AkShare 财务事实 + 巨潮披露）。
可选：`FINANCIAL_RAG_BACKEND=langgraph_rag` 时接入上层 RetrievalStrategy（需调用方注入）。
测试：`FINANCIAL_RAG_BACKEND=test|inmemory`。
"""

from __future__ import annotations

import os
from typing import Any

from financial_agent.retrieval.ashare_runtime import build_ashare_runtime_retriever
from financial_agent.retrieval.financial_retriever import (
    FinancialRetriever,
    InMemoryFinancialBackend,
)


def _env_backend() -> str:
    return os.getenv("FINANCIAL_RAG_BACKEND", "").strip().lower()


def build_inmemory_retriever_for_tests(
    documents: list[dict[str, Any]] | None = None,
) -> FinancialRetriever:
    """仅测试显式 fallback。"""
    return FinancialRetriever(
        backend=InMemoryFinancialBackend(documents=documents),
        backend_kind="inmemory_test_only",
    )


def build_default_retriever(
    *,
    langgraph_strategy: Any | None = None,
) -> FinancialRetriever:
    """默认构建真实 A 股 runtime 检索器。

    若环境变量 FINANCIAL_RAG_BACKEND=langgraph_rag 且提供 strategy，则使用 langgraph_rag。
    否则始终使用 ashare_runtime（结构化事实源），不强依赖向量库。
    """
    backend = _env_backend()
    if backend in {"inmemory", "memory", "test"}:
        return build_inmemory_retriever_for_tests()
    if backend in {"langgraph_rag", "rag"} and langgraph_strategy is not None:
        return build_langgraph_rag_retriever(langgraph_strategy)
    return build_ashare_runtime_retriever()


def build_langgraph_rag_retriever(
    strategy: Any,
    *,
    backend_kind: str = "langgraph_rag",
) -> FinancialRetriever:
    """包装上游 langgraph_rag RetrievalStrategy（可选能力，非默认生产路径）。"""
    from financial_agent.retrieval.financial_retriever import LangGraphRagBackend

    return FinancialRetriever(
        backend=LangGraphRagBackend(strategy),
        backend_kind=backend_kind,
        strategy_name=getattr(strategy, "name", "unknown"),
    )
