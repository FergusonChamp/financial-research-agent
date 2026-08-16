"""从环境变量组装真实 DeepSeek ModelRouter；缺 Key 硬失败。"""

from __future__ import annotations

from pathlib import Path

from agent_base.llm.providers.deepseek import DeepSeekProvider, resolve_deepseek_api_key
from agent_base.llm.registry import ProviderRegistry
from agent_base.llm.router import ModelRouter
from agent_base.tracing import TraceCollector

from financial_agent.llm.traced_router import TracedModelRouter

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODELS_YAML = ROOT / "configs" / "models.yaml"


class MissingDeepSeekAPIKeyError(RuntimeError):
    """未配置 DeepSeek API Key。"""


def build_deepseek_router(
    *,
    models_yaml: Path = DEFAULT_MODELS_YAML,
    trace: TraceCollector | None = None,
    model_alias: str = "chat.default",
) -> TracedModelRouter:
    """从环境变量组装真实 DeepSeek ModelRouter；缺 Key 硬失败。"""
    key = resolve_deepseek_api_key()
    if not key:
        raise MissingDeepSeekAPIKeyError(
            "missing_deepseek_api_key: 请设置环境变量 DEEPSEEK_API_KEY。"
        )

    registry = ProviderRegistry()
    registry.register(DeepSeekProvider())
    path = Path(models_yaml)
    if not path.exists():
        raise FileNotFoundError(f"模型路由配置不存在: {path}")
    inner = ModelRouter.from_yaml(path, registry)

    default_model = "deepseek-v4-pro"
    try:
        _, route = inner.resolve(model_alias)
        default_model = route.model
    except Exception:  # noqa: BLE001
        pass

    return TracedModelRouter(
        inner,
        trace=trace,
        provider="deepseek",
        model_alias=model_alias,
        default_model=default_model,
    )


__all__ = [
    "MissingDeepSeekAPIKeyError",
    "build_deepseek_router",
    "resolve_deepseek_api_key",
]
