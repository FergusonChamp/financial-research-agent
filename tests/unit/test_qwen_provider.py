"""QwenProvider 环境变量解析测试。"""

from __future__ import annotations

import pytest

from agent_base.llm.providers.qwen import QwenProvider, resolve_qwen_api_key


def test_resolve_prefers_dashscope_dot_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    monkeypatch.delenv("QWEN_API_KEY", raising=False)
    monkeypatch.setenv("dashscope.api_key", "sk-from-dot-env")
    assert resolve_qwen_api_key() == "sk-from-dot-env"
    assert QwenProvider()._api_key == "sk-from-dot-env"


def test_resolve_falls_back_to_dashscope_then_qwen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("dashscope.api_key", raising=False)
    monkeypatch.delenv("QWEN_API_KEY", raising=False)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-dashscope")
    assert resolve_qwen_api_key() == "sk-dashscope"

    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    monkeypatch.setenv("QWEN_API_KEY", "sk-qwen")
    assert resolve_qwen_api_key() == "sk-qwen"


def test_explicit_api_key_overrides_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("dashscope.api_key", "sk-env")
    assert resolve_qwen_api_key("sk-explicit") == "sk-explicit"
    assert QwenProvider(api_key="sk-explicit")._api_key == "sk-explicit"


def test_resolve_empty_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("dashscope.api_key", raising=False)
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    monkeypatch.delenv("QWEN_API_KEY", raising=False)
    assert resolve_qwen_api_key() == ""
