"""数据源 API Key 解析（缺省时返回空串，由调用方降级）。"""

from __future__ import annotations

import os


def _windows_user_env(name: str) -> str:
    """读取 HKCU\\Environment（兼容进程未继承新设用户变量的情况）。"""
    if os.name != "nt":
        return ""
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Environment") as key:
            value, _ = winreg.QueryValueEx(key, name)
            return str(value or "").strip()
    except OSError:
        return ""


def _resolve_env(name: str, explicit: str | None = None) -> str:
    # explicit=None → 查环境；explicit="" → 故意禁用（不回落到用户环境变量）
    if explicit is not None:
        return str(explicit).strip()
    return (os.getenv(name) or "").strip() or _windows_user_env(name)


def resolve_tushare_token(explicit: str | None = None) -> str:
    """解析 Tushare Pro Token：显式参数 → TUSHARE_TOKEN。"""
    return _resolve_env("TUSHARE_TOKEN", explicit)


def resolve_tavily_api_key(explicit: str | None = None) -> str:
    """解析 Tavily API Key：显式参数 → TAVILY_API_KEY。"""
    return _resolve_env("TAVILY_API_KEY", explicit)


__all__ = ["resolve_tushare_token", "resolve_tavily_api_key"]
