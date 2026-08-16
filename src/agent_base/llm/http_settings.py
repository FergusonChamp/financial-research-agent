"""LLM HTTP 客户端运行时设置（代理继承、超时）。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from urllib.parse import urlparse

import httpx

_PROXY_ENV_KEYS = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)

_TRUE = frozenset({"1", "true", "yes", "on"})


def _env_bool(name: str, *, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    return str(raw).strip().lower() in _TRUE


def _env_float(name: str, *, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    return float(raw)


@dataclass(frozen=True)
class LlmHttpSettings:
    """OpenAI 兼容 HTTP 客户端设置。"""

    trust_env: bool = False
    timeout_seconds: float = 60.0
    max_retries: int = 2


def load_llm_http_settings() -> LlmHttpSettings:
    """从环境变量加载；默认不信任系统代理。"""
    return LlmHttpSettings(
        trust_env=_env_bool("LLM_TRUST_ENV", default=False),
        timeout_seconds=_env_float("LLM_TIMEOUT_SECONDS", default=60.0),
        max_retries=2,
    )


def proxy_env_detected() -> bool:
    """是否存在常见代理环境变量（不论 trust_env）。"""
    return any(bool(os.getenv(k)) for k in _PROXY_ENV_KEYS)


def proxy_env_summary() -> dict[str, str]:
    """返回已设置的代理环境变量（值原样）。"""
    out: dict[str, str] = {}
    for key in _PROXY_ENV_KEYS:
        val = os.getenv(key)
        if val:
            out[key] = val
    return out


def endpoint_host(base_url: str) -> str:
    """从 base_url 提取主机名。"""
    parsed = urlparse(base_url if "://" in base_url else f"https://{base_url}")
    return parsed.hostname or base_url


def build_httpx_timeout(read_seconds: float) -> httpx.Timeout:
    """结构化超时：connect/pool 固定，read/write 随配置。"""
    read = max(1.0, float(read_seconds))
    return httpx.Timeout(connect=10.0, read=read, write=read, pool=10.0)


def describe_proxy_status(*, trust_env: bool) -> str:
    """错误文案用的代理状态说明。"""
    present = proxy_env_detected()
    if present and not trust_env:
        return "proxy env vars present but ignored (trust_env=false)"
    if present and trust_env:
        return "enabled"
    return "disabled"
