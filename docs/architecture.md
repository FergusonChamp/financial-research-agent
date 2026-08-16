# 架构

`agent-base` 是面向 Agent 项目的 **Shared Kernel（共享内核）**。

- 业务 Agent 位于**独立仓库**
- **LangGraph** 仍是编排器；本库不发明 DSL
- **不要**把本包当作 Agent 平台

## 分层

```text
Application (Knowledge / Research / Coding / …)
        │
        ▼
agent-base Shared Kernel
  agent_core · workflow · graph · llm · tools · prompt · prompt_injection · mcp · session
  context · retrieval · memory · evaluation · tracing
  storage · observability · security
        │
        ▼
LangGraph · LLM HTTP APIs · PG / Redis · Qdrant · MinIO · Langfuse
```

## 依赖规则

1. `agent_core` 不依赖 retrieval、memory 或 storage。
2. `workflow` 只定义 State 约定 + Runner；不含业务节点。
3. `llm` 是唯一与模型 HTTP API 通信的模块（可选 `ResilientModelRouter`）。
4. 工具经 `ToolRegistry` / `ToolExecutor` 执行；优先级：authz → Guard → permission → 超时。
5. 可选 SDK（`asyncpg`、`redis`、`minio`、`langfuse`）惰性加载。

## 模块一览

| 模块 | 状态 | 边界文档 |
|--------|---------|--------------|
| agent_core | 已实现 | — |
| llm | Provider + Router + Token/Cost + ResilientModelRouter | — |
| workflow | Runner + CheckpointStore + **RedisCheckpointStore**（invoke 自动 put） | — |
| graph | AgentState / AgentNode / LLMNode / RetrievalNode / as_langgraph_node | [graph](modules/graph.md) |
| tools | Registry + Executor + ToolSpec | — |
| prompt | 模板 / 版本 / 注册表 | [prompt](modules/prompt.md) |
| prompt_injection | NodePromptBinding / PromptInjector（节点 system → ContextItem） | [context](modules/context.md)（边界说明） |
| context | ContextItem / Policy / Builder（LLM 消息拼装） | [context](modules/context.md) |
| mcp | Protocol + ToolAdapter（无真实传输） | [mcp](modules/mcp.md) |
| session | Session + InMemory + **RedisSessionStore** | [session](modules/session.md) |
| observability | structlog + Tracer（可选 Langfuse） | — |
| [tracing](modules/tracing.md) | TraceRecord / Collector / JSON 落盘（内部观测） | 有 |
| [security](modules/security.md) | Auth / Authz / Guard | 有 |
| [storage](modules/storage.md) | PG / Redis / MinIO 客户端 | 有 |
| [retrieval](modules/retrieval.md) | Retriever + **QdrantVectorRetriever** | 有 |
| [memory](modules/memory.md) | Memory + InMemory + **RedisShortTermMemory** | 有 |
| [evaluation](modules/evaluation.md) | ExactMatch 冒烟 + **Trace 指标评测**（Recall@K / MRR） | 有 |
| assembly | YAML 加载 / 白名单过滤 helper | [assembly](modules/assembly.md) |

## 明确不在范围内

- 自研工作流 / 多智能体协商引擎
- 自研向量数据库
- 自研评测 SaaS / 实验平台
- 完整 RAG 解析与分块流水线（归属 Knowledge / Multimodal 项目）
- MCP 真实传输与业务 Server
