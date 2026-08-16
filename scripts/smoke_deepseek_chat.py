"""冒烟：用环境变量 DEEPSEEK_API_KEY 调用 DeepSeek chat.default。

用法（项目根目录）:
  python scripts/smoke_deepseek_chat.py

不提交真实 key；依赖本机已设置环境变量。
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) in sys.path:
    sys.path.remove(str(SRC))
sys.path.insert(0, str(SRC))

from agent_base.llm.providers.deepseek import DeepSeekProvider, resolve_deepseek_api_key  # noqa: E402
from agent_base.llm.registry import ProviderRegistry  # noqa: E402
from agent_base.llm.router import ModelRoute, ModelRouter  # noqa: E402
from agent_base.llm.types import ChatMessage, Role  # noqa: E402


async def main() -> int:
    key = resolve_deepseek_api_key()
    if not key:
        print(
            "未找到 API Key。请设置环境变量 DEEPSEEK_API_KEY。",
            file=sys.stderr,
        )
        return 1

    registry = ProviderRegistry()
    registry.register(DeepSeekProvider())
    router = ModelRouter(registry)
    router.add_route(
        ModelRoute(
            alias="chat.default",
            provider="deepseek",
            model="deepseek-v4-pro",
            params={"temperature": 0.2},
        )
    )

    result = await router.achat(
        "chat.default",
        [ChatMessage(role=Role.USER, content="用一句话介绍 LangGraph。")],
    )
    text = result.message.content if result.message else None
    print(text or "(空响应)")
    return 0 if text else 2


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
