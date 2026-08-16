"""PromptInjector / NodePromptBinding 单元测试。"""

from __future__ import annotations

import pytest

from agent_base.context import ContextBuilder, ContextItemType
from agent_base.prompt import PromptRegistry, PromptTemplate
from agent_base.prompt_injection import NodePromptBinding, PromptInjector


def test_node_prompt_binding_defaults() -> None:
    binding = NodePromptBinding(node_id="retrieve", prompt_id="rag_system")
    assert binding.node_id == "retrieve"
    assert binding.prompt_id == "rag_system"
    assert binding.priority == 100
    assert binding.variables == {}


def test_inject_renders_variables_and_builds_system_item() -> None:
    registry = PromptRegistry()
    registry.register(
        PromptTemplate(
            id="rag_system",
            name="RAG 系统提示",
            template="你是助手。领域：{domain}。",
            variables=["domain"],
        )
    )
    injector = PromptInjector(registry)
    binding = NodePromptBinding(
        node_id="answer",
        prompt_id="rag_system",
        priority=80,
        variables={"domain": "LangGraph"},
    )
    item = injector.inject(binding)

    assert item.id == "answer:rag_system"
    assert item.type == ContextItemType.SYSTEM
    assert item.content == "你是助手。领域：LangGraph。"
    assert item.priority == 80
    assert item.metadata == {"node_id": "answer", "prompt_id": "rag_system"}


def test_inject_missing_prompt_id_raises() -> None:
    injector = PromptInjector(PromptRegistry())
    binding = NodePromptBinding(node_id="n1", prompt_id="missing")
    with pytest.raises(KeyError, match="未知提示词"):
        injector.inject(binding)


def test_builder_accepts_injected_system_item() -> None:
    registry = PromptRegistry()
    registry.register(
        PromptTemplate(
            id="sys",
            name="系统",
            template="规则：只答知识库内容。",
            variables=[],
        )
    )
    item = PromptInjector(registry).inject(
        NodePromptBinding(node_id="generate", prompt_id="sys")
    )
    messages = ContextBuilder().build([item])
    assert messages == [
        {"role": "system", "content": "规则：只答知识库内容。"},
    ]
