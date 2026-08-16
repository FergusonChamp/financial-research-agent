# Tracing（内部 TraceRecord）

`agent_base.tracing` 提供**可落盘的内部追踪模型**，回答一次 Agent/RAG 请求「做了什么、多久、检索到什么、哪步失败」。

它与 [`observability.tracing`](../architecture.md) 中的 Langfuse `Tracer` Protocol **并存**：

| 包 | 用途 |
|----|------|
| `agent_base.tracing` | TraceRecord / Collector / JSON 文件；无外部依赖 |
| `agent_base.observability.tracing` | 可选 Langfuse SaaS 适配（NoOp 默认） |

未来可用 **Exporter** 把 `TraceRecord` 推到 Langfuse / OTLP，而无需改业务节点。

## 边界

- 属于 Shared Kernel 基础设施；业务仓（如 `langgraph_rag`）只消费。
- **不**绑定 LangGraph State / ContextBuilder / Retriever schema。
- 第一版存储：`logs/traces/trace_{trace_id}.json`（无数据库）。

## 核心类型

- `TraceRecord`：`trace_id`, `query`, `status`, `spans`, `metadata`
- `SpanRecord`：`name`, 时间与 `duration_ms`, `input` / `output`, `error`
- `TraceCollector`：`start_trace` / `end_trace` / `span()` context manager
- `JsonFileTraceStorage.save(trace)`

## RAG 接入

1. `RAG_TRACE=true` → `RagRuntimeConfig.trace_enabled`
2. `create_rag_runner` 创建 Collector + Storage，注入 `build_rag_graph`
3. workflow 用 thin wrapper 包住各节点（不改 `nodes.py` 业务逻辑）
4. `RAGRunner.run` 起止 trace 并落盘；`last_trace` 供 CLI 摘要

```bash
RAG_TRACE=true python scripts/chat_rag.py
```

## 未来 Exporter 设计

```text
TraceRecord ──► Exporter.to_langfuse() / to_otlp()
                      │
                      ▼
              外部观测系统
```

评测（evaluation）可：

- 读取 `logs/traces/*.json` 做离线分析；或
- 在 harness 中注入同一 `TraceCollector`，断言 retrieval span 的 chunk_id / score。
