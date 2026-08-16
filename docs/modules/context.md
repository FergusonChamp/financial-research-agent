# context — 模块边界

## 提供

| 类型 | 职责 |
|------|------|
| `ContextItem` / `ContextItemType` | 多源上下文片段协议（system / user / retrieval / memory / tool / state） |
| `ContextPolicy` / `apply_policy` | 去空、按 priority 排序、单条字符截断、条数上限 |
| `ContextBuilder` | `list[ContextItem]` → `list[dict]`（`role` / `content`） |

**不做**：调用 Retriever / Memory / Tools / LLM；token 预算；语义 rerank；写入 `BaseAgent.run`；读取 `PromptRegistry`。

## 与 RunContext 的边界

| 概念 | 位置 | 职责 |
|------|------|------|
| `RunContext` | `agent_core.context` | 租户 / 用户 / trace 等横切元数据 |
| Context Engineering | `agent_base.context` | 即将送入 LLM 的内容拼装 |

二者不要混用命名或互相依赖。

## 与 PromptInjector 的边界

| 模块 | 职责 |
|------|------|
| `agent_base.prompt` | prompt asset（模板 / 版本 / 渲染） |
| `agent_base.prompt_injection` | `NodePromptBinding` → 渲染 → `ContextItem(type=system)` |
| `agent_base.context` | 对已有 `ContextItem` 做策略与 message 拼装 |

依赖方向：`prompt_injection → prompt`、`prompt_injection → context`。**禁止** `context → prompt`；`ContextBuilder` 不感知 Registry。

## 数据流

```text
业务源（检索命中 / 记忆 / 工具结果 / 用户输入 / 系统提示）
        │  各自转成 ContextItem
        ▼
ContextPolicy（裁剪 / 排序）
        ▼
ContextBuilder.build → [{"role","content"}, ...]
        │
        ▼
业务侧再交给 ModelRouter / LangGraph 节点
```

依赖方向：本包只依赖 pydantic / stdlib；**禁止** import `retrieval` / `memory` / `tools` / `BaseAgent` / `prompt`。

## 为何不是 RAG 层

Retriever 产出「候选文档/片段」；Context 层决定「哪些片段、以什么顺序、以什么 role 进模型」。RAG 是 ContextItem 的一种来源，不是拼装器本身。业务 Knowledge Agent 在图节点里：`retrieve` → 包装为 `ContextItem(type=retrieval)` → `ContextBuilder.build`。

## 注入示例（业务侧）

```python
from agent_base.context import (
    ContextBuilder,
    ContextItem,
    ContextItemType,
    ContextPolicy,
)

hits = retriever.retrieve(query, top_k=5)  # 业务检索
items = [
    ContextItem(
        id="sys",
        type=ContextItemType.SYSTEM,
        content="你是知识助手。",
        priority=100,
    ),
    *[
        ContextItem(
            id=h.chunk_id,
            type=ContextItemType.RETRIEVAL,
            content=h.content,
            priority=int(h.score * 100),
            metadata={"source": h.source_path},
        )
        for h in hits
    ],
    ContextItem(
        id="q",
        type=ContextItemType.USER,
        content=query,
        priority=0,
    ),
]
messages = ContextBuilder(ContextPolicy(max_items=12)).build(items)
# messages → ModelRouter / ChatMessage 适配由业务完成
```

节点级 system prompt（经 Registry）请用 `agent_base.prompt_injection.PromptInjector`，再把返回的 `ContextItem` 并入上述列表。

## 未来扩展（本阶段不实现）

- 自定义 type→role 映射 / 前缀
- 多条 system 合并为一块
- 与 `llm.types.ChatMessage` 的适配器
- token 预算与动态裁剪
