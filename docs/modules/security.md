# security — 模块边界

## 提供

| 类型 | 角色 |
|------|------|
| `Principal` / `AuthenticationProvider` / `AllowAllAuth` | 认证 |
| `PermissionChecker` / AllowAll / DenyByDefault | 权限 |
| `ToolAuthorization` / AllowAll / Whitelist | 工具授权 |
| `Guard` / `GuardResult` / `AllowAllGuard` / `CompositeGuard` | 输入/工具/输出检查 |

`ToolExecutor` 执行顺序：`ToolAuthorization` → `Guard.check_tool_call` → `permission` 字段 → 超时执行。  
Guard **不**强制改写 `BaseAgent` 主路径；宿主在 run 前后调用 `check_input` / `check_output`（见 `apps/host_template` 与 `examples/recommended_assembly`）。

本库 `CheckpointStore`（含 `RedisCheckpointStore`）是业务 state 快照薄 KV，**不是** LangGraph 官方 `BaseCheckpointSaver`。

## 扩展

1. JWT / API Key 参考实现
2. IAM 替换 Provider，不改 Agent 调用点
