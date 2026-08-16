# assembly — 配置粘结 helper

## 提供

| 函数 | 职责 |
|------|------|
| `load_agent_yaml(path)` | YAML → `(AgentMetadata, AgentConfig)` |
| `filter_registry(registry, whitelist)` | 按白名单列出工具 |
| `build_whitelist_authz(config)` | 由 `tool_whitelist` 构建 `WhitelistToolAuthorization` |

## 设计

- **不**修改 `BaseAgent` 自动读配置调 LLM。
- `model_alias` / `embedding_alias` 由业务图节点读取 `agent.config.model_alias` 后调用 `ModelRouter` / `ResilientModelRouter`。
- `configs/agents/*.yaml` 可由 helper 加载，不再只是文档样例。

## 示例

见 `examples/recommended_assembly/`。
