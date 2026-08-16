"""assembly helper 测试。"""

from __future__ import annotations

from pathlib import Path

from agent_base.assembly import build_whitelist_authz, filter_registry, load_agent_yaml
from agent_base.tools.builtin import EchoTool
from agent_base.tools.registry import ToolRegistry

ROOT = Path(__file__).resolve().parents[2]


def test_load_agent_yaml_and_filter() -> None:
    metadata, config = load_agent_yaml(ROOT / "configs" / "agents" / "minimal.yaml")
    assert metadata.id == "minimal-echo"
    assert config.model_alias == "chat.default"
    assert config.tool_whitelist == ["echo"]

    registry = ToolRegistry()
    registry.register(EchoTool())
    tools = filter_registry(registry, config.tool_whitelist)
    assert [t.name for t in tools] == ["echo"]
    authz = build_whitelist_authz(config)
    assert "echo" in authz.whitelist
