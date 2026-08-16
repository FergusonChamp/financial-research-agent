"""默认 RAG backend 测试。"""

from __future__ import annotations

import os

from financial_agent.retrieval.rag_integration import (
    build_default_retriever,
    build_inmemory_retriever_for_tests,
)


def test_default_retriever_is_ashare_runtime_not_inmemory():
    os.environ.pop("FINANCIAL_RAG_BACKEND", None)
    retriever = build_default_retriever()
    assert not retriever.is_inmemory
    assert retriever.backend_kind == "ashare_runtime"


def test_inmemory_explicit_for_tests():
    os.environ["FINANCIAL_RAG_BACKEND"] = "test"
    try:
        retriever = build_default_retriever()
        assert retriever.is_inmemory
        assert retriever.backend_kind == "inmemory_test_only"
    finally:
        os.environ.pop("FINANCIAL_RAG_BACKEND", None)

    retriever = build_inmemory_retriever_for_tests()
    assert retriever.is_inmemory
    assert retriever.backend_kind == "inmemory_test_only"
