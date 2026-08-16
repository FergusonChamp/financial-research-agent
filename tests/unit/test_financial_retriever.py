"""检索适配层测试（不访问外网）。"""

from __future__ import annotations

import pytest

from financial_agent.evidence.schemas import Evidence
from financial_agent.retrieval.ashare_runtime import AshareRuntimeBackend, _rank_evidence
from financial_agent.retrieval.rag_integration import build_inmemory_retriever_for_tests


@pytest.mark.asyncio
async def test_inmemory_retriever_filters_company():
    docs = [
        {
            "chunk_id": "c1",
            "company": "贵州茅台",
            "document_type": "annual_report",
            "period": "2024",
            "date": "2025-03-31",
            "document": "ar2024",
            "source": "fixture",
            "content": "贵州茅台2024年营业收入增长",
        },
        {
            "chunk_id": "c2",
            "company": "宁德时代",
            "document_type": "annual_report",
            "period": "2024",
            "document": "ar2024",
            "source": "fixture",
            "content": "宁德时代电池装机量",
        },
    ]
    retriever = build_inmemory_retriever_for_tests(docs)
    hits = await retriever.search(
        "营收 净利润",
        filters={
            "company": "贵州茅台",
            "document_type": ["annual_report", "announcement"],
        },
    )
    assert hits
    assert all(h.metadata.get("company") == "贵州茅台" for h in hits)


def test_rank_evidence_prefers_query_tokens():
    evidence = [
        Evidence(
            id="e1",
            source="a",
            document="公告",
            content="无关内容",
            metadata={"document_type": "announcement"},
            score=0.4,
        ),
        Evidence(
            id="e2",
            source="b",
            document="财务摘要",
            content="营业收入 净利润 EPS",
            metadata={"document_type": "annual_report"},
            score=0.4,
        ),
    ]
    ranked = _rank_evidence(evidence, "营业收入 净利润")
    assert ranked[0].id == "e2"


@pytest.mark.asyncio
async def test_ashare_runtime_backend_requires_ticker():
    backend = AshareRuntimeBackend()
    hits = await backend.retrieve(["营收"], top_k=3, filters={"company": "贵州茅台"})
    assert hits == []
