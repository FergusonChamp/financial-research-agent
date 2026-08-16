"""可选组装 helper：加载 Agent YAML、按白名单过滤工具等。

不把 BaseAgent 做成上帝对象；业务侧显式调用这些 helper。
`model_alias` 应由业务图节点读取 `AgentConfig.model_alias` 再调 ModelRouter。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from agent_base.agent_core.config import AgentConfig
from agent_base.agent_core.metadata import AgentMetadata
from agent_base.security.tool_authz import WhitelistToolAuthorization
from agent_base.tools.registry import ToolRegistry


def load_agent_yaml(path: str | Path) -> tuple[AgentMetadata, AgentConfig]:
    """
    从 YAML 加载 AgentMetadata + AgentConfig。

    元数据字段：id/name/version/owner/description/tags/capabilities
    配置字段：model_alias/embedding_alias/timeout_seconds/max_concurrency/
              tool_whitelist/feature_flags/extra
    """
    data: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    metadata = AgentMetadata(
        id=str(data["id"]),
        name=str(data.get("name", data["id"])),
        version=str(data.get("version", "0.1.0")),
        owner=str(data.get("owner", "")),
        description=str(data.get("description", "")),
        tags=list(data.get("tags") or []),
        capabilities=list(data.get("capabilities") or []),
    )
    config = AgentConfig(
        model_alias=str(data.get("model_alias", "chat.default")),
        embedding_alias=str(data.get("embedding_alias", "embed.default")),
        timeout_seconds=float(data.get("timeout_seconds", 120.0)),
        max_concurrency=int(data.get("max_concurrency", 8)),
        tool_whitelist=(
            list(data["tool_whitelist"]) if data.get("tool_whitelist") is not None else None
        ),
        feature_flags=dict(data.get("feature_flags") or {}),
        extra=dict(data.get("extra") or {}),
    )
    return metadata, config


def filter_registry(registry: ToolRegistry, whitelist: list[str] | None) -> list:
    """按白名单返回工具列表；whitelist 为 None 时返回全部。"""
    return registry.list(whitelist=whitelist)


def build_whitelist_authz(config: AgentConfig) -> WhitelistToolAuthorization:
    """根据 AgentConfig.tool_whitelist 构建工具授权器。"""
    return WhitelistToolAuthorization(whitelist=list(config.tool_whitelist or []))
