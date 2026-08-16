"""DeepSeek router 组装与缺 Key 硬失败。"""

from __future__ import annotations

import pytest

from financial_agent.llm.deepseek_router import (
    MissingDeepSeekAPIKeyError,
    build_deepseek_router,
)
from financial_agent.runner import run_research


def test_missing_deepseek_key_raises(monkeypatch, tmp_path):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    models = tmp_path / "models.yaml"
    models.write_text(
        "routes:\n  chat.default:\n    provider: deepseek\n    model: deepseek-v4-pro\n",
        encoding="utf-8",
    )
    with pytest.raises(MissingDeepSeekAPIKeyError):
        build_deepseek_router(models_yaml=models)


@pytest.mark.asyncio
async def test_run_research_fails_without_key(monkeypatch, tmp_path):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    # 提供合法 models.yaml 路径，但 Key 为空
    models = tmp_path / "models.yaml"
    models.write_text(
        "routes:\n  chat.default:\n    provider: deepseek\n    model: deepseek-v4-pro\n",
        encoding="utf-8",
    )
    result = await run_research(
        "分析宁德时代",
        models_yaml=models,
        require_llm=True,
        save_trace=False,
    )
    assert result.success is False
    assert result.status == "failed"
    assert "missing_deepseek_api_key" in (result.error or "")


@pytest.mark.asyncio
async def test_traced_router_records_llm_calls():
    from agent_base.llm.types import ChatMessage, ChatResult, Role
    from agent_base.tracing import TraceCollector
    from financial_agent.llm.traced_router import TracedModelRouter, set_llm_node

    class _Stub:
        async def achat(self, alias, messages, **kwargs):
            return ChatResult(
                message=ChatMessage(role=Role.ASSISTANT, content='{"ok":true}'),
                model="stub-model",
                usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            )

    trace = TraceCollector()
    trace.start_trace("q")
    router = TracedModelRouter(_Stub(), trace=trace, provider="test")
    set_llm_node("create_plan")
    await router.achat("chat.default", [ChatMessage(role=Role.USER, content="hi")])
    assert len(router.llm_calls) == 1
    assert router.llm_calls[0]["node"] == "create_plan"
    assert router.llm_calls[0]["token_usage"]["total_tokens"] == 15
    names = [s.name for s in trace.current_trace.spans]
    assert "llm:achat" in names
