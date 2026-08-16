"""Agent 配置（Pydantic）。密钥仅按名称引用，不内联明文。"""

from __future__ import annotations

from pydantic import BaseModel, Field


class AgentConfig(BaseModel):
    """Agent 实例的运行时配置。"""

    model_alias: str = "chat.default"
    embedding_alias: str = "embed.default"
    timeout_seconds: float = 120.0
    max_concurrency: int = 8
    tool_whitelist: list[str] | None = None
    feature_flags: dict[str, bool] = Field(default_factory=dict)
    extra: dict[str, object] = Field(default_factory=dict)
