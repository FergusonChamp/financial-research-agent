"""DeepSeek 提供者（OpenAI 兼容）。"""

from __future__ import annotations

import os

from agent_base.llm.providers._openai_compat import OpenAICompatibleProvider


def resolve_deepseek_api_key(explicit: str | None = None) -> str:
    """解析 DeepSeek API Key。

    优先级：显式参数 → DEEPSEEK_API_KEY。
    """
    if explicit:
        return explicit
    return os.getenv("DEEPSEEK_API_KEY", "").strip()


class DeepSeekProvider(OpenAICompatibleProvider):
    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
        name: str = "deepseek",
    ) -> None:
        super().__init__(
            name=name,
            api_key=resolve_deepseek_api_key(api_key),
            base_url=base_url or os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            timeout=timeout,
        )
