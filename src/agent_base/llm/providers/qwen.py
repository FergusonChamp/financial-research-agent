"""通义千问（DashScope OpenAI 兼容）提供者。"""

from __future__ import annotations

import os

from agent_base.llm.providers._openai_compat import OpenAICompatibleProvider

_DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"


def resolve_qwen_api_key(explicit: str | None = None) -> str:
    """解析 DashScope / 通义 API Key。

    优先级：显式参数 → dashscope.api_key → DASHSCOPE_API_KEY → QWEN_API_KEY。
    """
    if explicit:
        return explicit
    for name in ("dashscope.api_key", "DASHSCOPE_API_KEY", "QWEN_API_KEY"):
        value = os.getenv(name)
        if value:
            return value
    return ""


class QwenProvider(OpenAICompatibleProvider):
    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
        name: str = "qwen",
    ) -> None:
        super().__init__(
            name=name,
            api_key=resolve_qwen_api_key(api_key),
            base_url=base_url or os.getenv("QWEN_BASE_URL", _DEFAULT_BASE_URL),
            timeout=timeout,
        )
