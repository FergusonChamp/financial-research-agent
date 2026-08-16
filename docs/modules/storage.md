# storage — 模块边界

## Phase 1 提供

| 类型 | 角色 |
|------|------|
| `PostgresSettings` / `PostgresClient` | DSN + 连接池 + `healthcheck` / `fetch` |
| `RedisSettings` / `RedisClient` | URL + `get` / `set` + `healthcheck` |
| `MinioSettings` / `MinioClient` | Bucket ensure + `put_object` + `healthcheck` |
| `RunRepository` | 运行持久化的 Protocol 占位 |

SDK（`asyncpg`、`redis`、`minio`）在 `connect()` / 首次使用时**惰性**导入。
安装方式：

```bash
pip install -e ".[storage]"
```

Base 中不含领域业务 SQL，也不含 ORM 层。

## Phase 2+ 扩展

1. 为 run/session 审计行提供具体 `RunRepository`。
2. 共享迁移约定（Alembic）由平台运维或首个 Agent 项目拥有 — 不要做成厚重的 Base ORM。
3. 如需，为 Multimodal Document Agent 提供对象生命周期薄辅助（前缀、保留策略）。

## 本地基础设施

```bash
docker compose up -d
```

| 服务 | 端口 |
|---------|------|
| PostgreSQL | 5432 |
| Redis | 6379 |
| MinIO | 9000 / 9001 |

默认凭据见 [`.env.example`](../../.env.example)。
