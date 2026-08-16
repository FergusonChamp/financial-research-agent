# memory — 模块边界

## 提供

| 类型 | 角色 |
|------|------|
| `Memory` / `MemoryItem` | 统一协议：`save` / `search` / `delete` |
| `ShortTermMemory` | 旧协议：`get` / `put` / `clear` |
| `InMemoryShortTermMemory` | 内存实现 |
| `RedisShortTermMemory` | Redis 默认短期后端（需 `[storage]`） |
| `LongTermMemory` / `InMemoryLongTermMemory` / `NoOpLongTermMemory` | 长期协议与内存实现 |

**禁止**（本库不做）：自动摘要、智能遗忘、向量长期记忆。

## 扩展

业务可在长期记忆上自建摘要策略或向量索引，不放入 Shared Kernel。
