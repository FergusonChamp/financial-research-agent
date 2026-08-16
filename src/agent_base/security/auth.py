"""认证提供者协议。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass
class Principal:
    subject: str
    tenant_id: str = "default"
    roles: list[str] = field(default_factory=list)
    permissions: list[str] = field(default_factory=list)
    claims: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class AuthenticationProvider(Protocol):
    async def authenticate(self, credentials: dict[str, Any]) -> Principal:
        """从请求凭证解析身份（JWT / API key 等）。"""
        ...


class AllowAllAuth:
    """Phase 1 默认实现 — 接受任意凭证为匿名/开发主体。"""

    async def authenticate(self, credentials: dict[str, Any]) -> Principal:
        subject = str(credentials.get("api_key") or credentials.get("sub") or "anonymous")
        tenant = str(credentials.get("tenant_id") or "default")
        return Principal(subject=subject, tenant_id=tenant, roles=["dev"], permissions=["*"])
