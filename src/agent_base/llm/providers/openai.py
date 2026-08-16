"""OpenAI 提供者（OpenAI 兼容 HTTP）。"""

from __future__ import annotations

import os

from agent_base.llm.providers._openai_compat import OpenAICompatibleProvider


class OpenAIProvider(OpenAICompatibleProvider):
    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
        name: str = "openai",
    ) -> None:
        super().__init__(
            name=name,
            api_key=api_key or os.getenv("OPENAI_API_KEY", ""),
            base_url=base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            timeout=timeout,
        )
