"""MCP 基础能力：协议、适配器与 NoOp 实现（无真实传输）。"""

from agent_base.mcp.adapter import MCPToolAdapter, descriptors_to_tools
from agent_base.mcp.client import MCPClient, NoOpMCPClient
from agent_base.mcp.server import MCPServer, NoOpMCPServer
from agent_base.mcp.types import MCPCallResult, MCPToolDescriptor

__all__ = [
    "MCPCallResult",
    "MCPClient",
    "MCPServer",
    "MCPToolAdapter",
    "MCPToolDescriptor",
    "NoOpMCPClient",
    "NoOpMCPServer",
    "descriptors_to_tools",
]
