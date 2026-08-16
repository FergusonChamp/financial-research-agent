# session — 模块边界

## 提供

| 类型 | 角色 |
|------|------|
| `Session` | id / tenant_id / user_id / metadata / 时间戳 |
| `SessionStore` | create / get / update / delete / list |
| `InMemorySessionStore` | 内存实现 |
| `RedisSessionStore` | Redis 默认后端（`agent:session:{id}`，需 `[storage]`） |

与 `RunContext.session_id` 对齐：宿主创建 Session 后写入上下文，Runner 用其作 `thread_id`。

## 扩展

- 可用 Postgres 自建 `SessionStore`（本库不强制）
- 不写业务领域 SQL
