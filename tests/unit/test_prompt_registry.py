"""提示词注册表测试。"""

from __future__ import annotations

import pytest

from agent_base.prompt import PromptRegistry, PromptTemplate


def test_register_version_and_render() -> None:
    registry = PromptRegistry()
    registry.register(
        PromptTemplate(
            id="greet",
            name="问候",
            template="你好，{name}！",
            variables=["name"],
        ),
        version="1",
    )
    registry.register(
        PromptTemplate(
            id="greet",
            name="问候",
            template="Hello, {name}!",
            variables=["name"],
        ),
        version="2",
    )
    assert registry.list("greet") == ["1", "2"]
    assert registry.render("greet", {"name": "Ada"}) == "Hello, Ada!"
    assert registry.get("greet", version="1").render({"name": "Ada"}) == "你好，Ada！"


def test_unknown_prompt() -> None:
    registry = PromptRegistry()
    with pytest.raises(KeyError, match="未知提示词"):
        registry.get("missing")
