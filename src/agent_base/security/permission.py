"""权限检查接口。"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from agent_base.security.auth import Principal


@runtime_checkable
class PermissionChecker(Protocol):
    async def check(self, principal: Principal, action: str, resource: str) -> bool:
        ...


class AllowAllPermissionChecker:
    async def check(self, principal: Principal, action: str, resource: str) -> bool:
        return True


class DenyByDefaultPermissionChecker:
    """仅当 principal.permissions 包含 action、resource 或 '*' 时允许。"""

    async def check(self, principal: Principal, action: str, resource: str) -> bool:
        perms = set(principal.permissions)
        if "*" in perms or action in perms or f"{action}:{resource}" in perms:
            return True
        return False
