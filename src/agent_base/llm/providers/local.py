"""通过 vLLM / Ollama 的 OpenAI 兼容端点访问本地模型。"""

from __future__ import annotations

import os

from agent_base.llm.providers._openai_compat import OpenAICompatibleProvider


class LocalProvider(OpenAICompatibleProvider):
    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float | None = 120.0,
        name: str = "local",
    ) -> None:
        super().__init__(
            name=name,
            api_key=api_key or os.getenv("LOCAL_LLM_API_KEY", "ollama"),
            base_url=base_url or os.getenv("LOCAL_LLM_BASE_URL", "http://localhost:11434/v1"),
            timeout=timeout,
        )
