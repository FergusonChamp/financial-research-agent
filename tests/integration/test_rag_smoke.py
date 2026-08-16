"""RAG 端到端集成冒烟（真实 Qdrant + LLM）。

默认 skip。启用方式：

  set QDRANT_RUNNING=true
  # 并配置 DASHSCOPE_API_KEY / QWEN_API_KEY / dashscope.api_key
  pytest -q tests/integration

不在 `pytest tests/unit` 中执行。
"""

from __future__ import annotations

import os

import pytest

from agent_base.llm.providers.qwen import resolve_qwen_api_key
from langgraph_rag.runtime import RagRuntimeConfig, create_rag_runner

_qdrant_on = os.getenv("QDRANT_RUNNING", "").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
_has_key = bool(resolve_qwen_api_key())

pytestmark = pytest.mark.skipif(
    not (_qdrant_on and _has_key),
    reason="需要 QDRANT_RUNNING=true 且已配置 DashScope/Qwen API Key",
)


@pytest.mark.asyncio
async def test_rag_smoke_query_returns_nonempty_answer() -> None:
    config = RagRuntimeConfig.from_env()
    runner = create_rag_runner(config)
    answer = await runner.run("What is LangGraph?")
    assert isinstance(answer, str)
    assert answer.strip()
