"""诊断 LLM HTTP 连通性：endpoint / 代理环境 / trust_env / 一次 chat。

用法（项目根目录）:
  python scripts/check_llm_connection.py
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

from agent_base.llm.http_settings import (  # noqa: E402
    describe_proxy_status,
    load_llm_http_settings,
    proxy_env_summary,
)
from agent_base.llm.providers.deepseek import DeepSeekProvider, resolve_deepseek_api_key  # noqa: E402
from agent_base.llm.types import ChatMessage, ChatRequest, Role  # noqa: E402


def _mask(value: str, *, keep: int = 8) -> str:
    if len(value) <= keep:
        return "***"
    return value[:keep] + "…"


async def main() -> int:
    settings = load_llm_http_settings()
    provider = DeepSeekProvider()
    print("=== LLM connection check ===")
    print(f"1. API endpoint: {provider._base_url}")  # noqa: SLF001
    print("2. Proxy env:")
    proxies = proxy_env_summary()
    if not proxies:
        print("   (none)")
    else:
        for key, val in proxies.items():
            print(f"   {key}={_mask(val)}")
    print(f"3. trust_env setting: LLM_TRUST_ENV effective={settings.trust_env}")
    print(f"   status: {describe_proxy_status(trust_env=settings.trust_env)}")
    print(f"   timeout_seconds={settings.timeout_seconds}")

    key = resolve_deepseek_api_key()
    if not key:
        print(
            "4. Chat test: SKIP (no API key; set DEEPSEEK_API_KEY)",
            file=sys.stderr,
        )
        return 1

    print("4. Chat completion test…")
    try:
        result = await provider.achat(
            ChatRequest(
                model="deepseek-v4-pro",
                messages=[ChatMessage(role=Role.USER, content="Reply with OK")],
                temperature=0.0,
                max_tokens=16,
            )
        )
        text = (result.message.content or "").strip()
        print(f"   OK: {text[:200]!r}")
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"   FAIL: {exc}", file=sys.stderr)
        return 2
    finally:
        await provider.aclose()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
