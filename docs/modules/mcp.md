# mcp — 模块边界

## 提供

| 类型 | 职责 |
|------|------|
| `MCPToolDescriptor` / `MCPCallResult` | 通用描述结构 |
| `MCPClient` / `NoOpMCPClient` | 客户端协议 + 空实现 |
| `MCPServer` / `NoOpMCPServer` | 服务端协议占位 |
| `MCPToolAdapter` | 将 MCP 工具适配为 `Tool` / `ToolSpec` |

**不实现** stdio/HTTP 真实传输与业务 Server。

## 扩展

- 在业务仓接入官方 MCP SDK，实现 `MCPClient`
- 通过 `descriptors_to_tools` 注册到 `ToolRegistry`
