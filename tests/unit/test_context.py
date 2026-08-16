"""通用 Context Engine 基础测试。"""

from __future__ import annotations

from financial_agent.context import (
    ContextSource,
    NODE_CONTEXT_POLICIES,
    create_default_context_engine,
)


def test_planner_excludes_retrieval_docs():
    engine = create_default_context_engine()
    result = engine.build(
        NODE_CONTEXT_POLICIES["planner"],
        ContextSource(
            state={
                "query": "分析贵州茅台",
                "intent": {"focus_areas": ["financials"]},
                "entity": {"name": "贵州茅台", "ticker": "600519"},
                "analysis_period": {"label": "2021-2024"},
                "evidence_ledger": [
                    {"id": "e1", "content": "不应进入 Planner"}
                ],
            },
            capabilities=[
                {"name": "financial_retrieval", "description": "检索财务数据"}
            ],
        ),
    )
    ids = {item.id for item in result.items}
    assert "question" in ids
    assert "capabilities" in ids
    assert "evidence" not in ids
    assert "不应进入 Planner" not in result.serialized
