# LangGraph_RAG — Project Capability Audit

**Date:** 2026-07-31  
**Scope:** `src/`, `scripts/`, `tests/`, `docs/`, `data/`（重点 `langgraph_rag` / `agent_base` / `rag_app`）  
**Method:** 只读代码审计；本文件为审计产物，**未修改业务代码**。

---

## Completed

端到端可跑通、被 runtime 调用、且有测试或脚本实证的能力。

### Offline RAG 链路

| Step | Status | Runtime 调用 | Tests |
|------|--------|--------------|-------|
| Knowledge base (`data/knowledge_base/langgraph` + MANIFEST) | 真实 | `process_documents.py` | dataset audit / KB 脚本 |
| Cleaner | 真实 | `clean_document` / `clean_markdown` | cleaner / process 路径 |
| Chunk（recursive / fixed / markdown / semantic / parent_child） | 真实 | `chunk_documents.py`、`prepare_indexes.py`、`index_prep` | `test_chunking_strategy.py`、`test_chunk_schema.py` |
| Embedding（DashScope `text-embedding-v3`，dim=1024，batch/retry/timeout） | 真实 | `index_chunks.py`、`EmbeddingIndexer` | embedder / indexing 单测 |
| Qdrant upsert / search / recreate | 真实 | `QdrantVectorStore` + docker compose | `test_vectorstore.py` |

### Online RAG 链路（影响答案的部分）

| Step | Status | Runtime 调用 | Tests |
|------|--------|--------------|-------|
| Dense retrieval + `top_k` | 真实 | `create_rag_runner` → `DenseVectorRetrievalStrategy` | `test_retrieval_strategy.py`、`test_rag_pipeline_nodes.py` |
| Generation（system prompt + context_items + query → Qwen） | 真实 | `LLMNode` via `create_generation_node` | graph / LLM 相关单测 |
| LangGraph 线性 compile + `ainvoke` / `astream` | 真实 | CLI `RAGRunner.run`；`graph.astream` | `test_workflow_compile_ainvoke`、`test_rag_app` |
| Tracing（TraceCollector + JSON 落盘） | 真实 | `RAG_TRACE` / `trace_enabled=True` | `test_tracing.py` |
| Evaluation 框架（dataset / metrics / mock runner / report） | 真实 | `run_rag_benchmark.py`、`evaluate_rag.py` | `test_experiment_framework.py`、`test_rag_benchmark.py`、`test_evaluation_metrics.py` |
| WS 聊天、Sources 展示、Evaluation 页入口、chunk 库切换 | 真实 | `rag_app` | `test_rag_app.py` |

### Chunk 系统（纠正常见误解）

下列策略**已实现且有单测**（并非 Missing）：

- **recursive**（含 overlap、章节感知）
- **fixed size**（sliding window + overlap）
- **markdown header**
- **semantic**（需 `embed_fn`；`prepare_indexes` / experiment 路径有注入）
- **parent-child**（child 检索 + `parent_content` 可展开）

---

## Partial

有实现或骨架，但未充分驱动答案 / 未完全接线 / 观测或产品不完整。

### 1. RAG 完整链路逐步判定

```text
knowledge_base → cleaner → chunk → embedding → Qdrant
        → retrieval → rerank → context → generation → verification
```

| Step | 真实实现? | 被 runtime 调用? | 有测试? | 判定 |
|------|-----------|------------------|---------|------|
| knowledge_base | Yes | Yes（offline scripts） | Yes | **Completed** |
| cleaner | Yes | Yes | Yes | **Completed** |
| chunk | Yes（5 策略） | Yes | Yes | **Completed**（CLI semantic 无 embed_fn 时易失败 → Partial 运维） |
| embedding | Yes | Yes | Yes | **Completed** |
| Qdrant | Yes | Yes | Yes | **Completed**（payload 偏瘦 → Partial） |
| retrieval | Yes（dense） | Yes | Yes | **Completed**（仅 dense） |
| rerank | Passthrough 真实代码 | Yes（无效果） | Yes（passthrough） | **Partial / placeholder 行为** |
| context | ContextBuilder 真实 | Yes，但 generation **不消费** `messages` | 间接 | **Partial** |
| generation | Yes | Yes | Yes | **Completed** |
| verification | 规则真实 | Yes，**不改答案** | Yes | **Partial** |

### 2. LangGraph 真实 DAG

```text
START
  → router
  → query_enhancer
  → retrieval
  → rerank
  → context
  → generation
  → verification
  → END
```

**无 conditional edge**：`need_rag` 写入状态但不分支。

#### 每节点：输入 / 输出 / Trace / Evaluation 影响

| Node | 输入（主要） | 输出（主要） | Trace（`tracing_wrap.extract_span_io`） | Evaluation 影响 |
|------|--------------|--------------|----------------------------------------|-----------------|
| **router** | `query` | `need_rag`, `route_reason` | in: query；out: need_rag/reason | 无（不改检索） |
| **query_enhancer** | `query` | `rewritten_queries`（通常单条规范化） | in: query；out: rewritten_queries | 弱（仅规范化） |
| **retrieval** | `rewritten_queries[0]` 或 `query` | `retrieved_chunks`, `context_items` | in: query；out: chunks{id,score,source}；meta: strategy | **主路径**：recall/MRR/precision/citation 依赖此 span |
| **rerank** | `retrieved_chunks` | 同序 chunks + 刷新 `context_items` | in/out: chunk_count | 当前无排序变化 → 指标不变 |
| **context** | `context_items` | `messages`（**LLM 不用**） | item_count / message_count / chars | 间接；评测读 retrieval/generation |
| **generation** | `context_items` + `query`（内部重建消息） | `answer` | in: message_count（来自 state.messages，易不准）；out: answer；meta: model_alias | **主路径**：keyword / answer / judge |
| **verification** | `answer`, `context_items` | `verified`, `verification_result` | out: verified/reason | 未门禁答案；指标不依赖 |

#### State（`RAGAgentState`）

- 写入：`need_rag`, `route_reason`, `rewritten_queries`, `retrieved_chunks`, `answer`, `verified`, `verification_result`（及基类 `query` / `context_items` / `messages`）
- **下游未消费：** `need_rag` / `verified`（不拦截）；`messages`（generation 重建）

### 3. Retrieval

| Capability | Status |
|------------|--------|
| Dense retrieval | **Completed** |
| top_k | **Completed**（config / session /） |
| Metadata on chunks（schema） | **Completed**（切块侧） |
| Metadata filter at search | **Partial/placeholder**（`MetadataFilterRetrievalStrategy` 透传 dense；Qdrant `search` 无 filter） |
| Hybrid / BM25 | **Missing**（`NotImplementedError`） |
| Multi-query | **Missing**（enhancer 仅 normalize） |
| Rerank（有效） | **Missing**（仅 Passthrough；`ExperimentConfig.rerank` 未接线） |

### 4. Observability（Trace 字段）

| 期望字段 | 是否包含 | 说明 |
|----------|----------|------|
| query | Yes | router / enhancer / retrieval input；trace 根记录有 query |
| retrieval chunks | Yes | 摘要：chunk_id, score, source_path（无全文） |
| score | Yes | 在 chunk 摘要中 |
| latency | Yes | span `duration_ms`；UI 另有 wall-clock |
| model | Partial | generation meta `model_alias`；非模型真实名/token |
| answer | Yes | generation output（截断） |
| error | Yes | span/trace status + error 字符串 |
| token usage / cost | **No**（主路径） | `ResilientModelRouter` / UsageCollector **未**接入 `create_rag_runner` |
| 真实 LLM messages | **No** | generation span 读的是 context 节点的 `messages`，缺 system+user |

### 5. Evaluation

| 组件 | Status | 说明 |
|------|--------|------|
| Dataset | Completed | `rag_benchmark_questions.json`（51）、generated、rag_testset |
| Metrics | Completed | recall@k, MRR, precision, citation, keyword, latency；可选 LLM judge |
| Runner | Completed | experiment runner + mock runner；live 需 Qdrant+Key |
| Report | Completed | `latest.json` / `ranking.md` / `report.md`；Evaluation 只读 |
| 比较 chunk 策略 | **可** | Stage A / baseline 网格 + 不同 `rag_exp_*` collection |
| 比较 retrieval 策略 | **不可真实比较** | 仅 dense 可跑；bm25/hybrid 抛错 |
| 比较 rerank 策略 | **不可真实比较** | 始终 Passthrough；config 开关未接线 |
| CI 指标门禁 | **Missing** | CI 仅 unit + ruff |

### 6.（交互页）

| 能力 | Status | 说明 |
|------|--------|------|
| Chat | Yes | `/` + WS `/ws/chat` |
| Streaming | Partial | **节点级** `astream(updates)`，非 token 流式 |
| Source display | Yes | retrieval 事件 → Sources 面板 |
| Trace 查看 | Partial | 时间线（primary/full nodes）+ `done.trace_id`；**无**浏览器内完整 JSON |
| Evaluation 入口 | Yes | 导航 `/evaluation`（只读磁盘结果） |
| Chunk strategy 切换 | Yes | 换预建 collection；缺库则禁用 |
| Retrieval 切换 | Dense only | bm25/hybrid UI 禁用 |
| Upload | Removed | 补库走独立脚本（有意） |

---

## Missing

明确未实现、或仅有失败桩的能力。

| 缺口 | 说明 |
|------|------|
| BM25 retrieval | `BM25RetrievalStrategy.retrieve` → `NotImplementedError` |
| Hybrid retrieval | 同上 |
| 有效 Rerank | 无 cross-encoder / API 实现；factory 不注入 |
| Multi-query / HyDE / LLM query rewrite | enhancer 仅规范化 |
| Qdrant payload filter | store.search 无 filter；metadata 策略透传 |
| Code-aware chunking | 无 CodeChunkingStrategy；代码块可能被切碎 |
| Hierarchical chunk（通用多级树） | 仅有 parent-child 两级，非通用层级索引 |
| Verification 门禁 / 重试 | 不阻断、不重写答案 |
| Citation 强制与答案绑定 | 评测有 citation 指标；生成侧弱 |
| Token/cost 进生产 trace | factory 用 plain `ModelRouter` |
| CI 上 live metric regression | 无阈值门禁 |
| token streaming、完整 trace 浏览器 | 未做 |
| 页面内跑 benchmark | Evaluation 只读 |
| Production auth / 多租户会话 | 应用进程内存；kernel `AllowAllAuth` |

---

## Technical debt

1. **Context 双路径：** `context` 节点写 `messages`，`LLMNode` 从 `context_items` 重建 → 观测与真实 LLM 输入不一致。  
2. **骨架节点名不副实：** router / enhancer / rerank / verification 跑满 DAG，但不改变（或几乎不改变）答案。  
3. **`ExperimentConfig.rerank` 死字段：** 实验配置与图组装脱节。  
4. **Qdrant payload 过瘦：** 难做按 category/path/chunker_type 过滤。  
5. **双套检索抽象：** `agent_base.retrieval` vs `langgraph_rag.retrieval`（业务用后者）；同名 `VectorRetriever` 易混淆。  
6. **文档漂移：** `docs/modules/chunking.md` 仍暗示 semantic 未实现——与代码不符。  
7. **CLI semantic chunk：** `chunk_documents.py` 未注入 `embed_fn` 时失败；实验路径才完整。  
8. **每消息 `create_rag_runner`：** 连接/客户端开销偏高。  
9. **Shared Kernel NoOp 面大：** Auth / Checkpoint / LongTerm / MCP 等占位——上生产前需显式选型，勿误以为已就绪。  
10. **Legacy `rerank_node`：** 兼容残留；workflow 用 `create_rerank_node`。

---

## Recommended roadmap

按**收益 / 可靠性**排序（非炫技）。

### P0 — 可靠 RAG 底线

| 项 | Why |
|----|-----|
| 统一 generation 上下文路径（消费 context 节点或删除其“假消息”角色） | 观测与行为一致 |
| Verification 可阻断或触发拒答/重试 | 降幻觉 |
| 答案侧 citation / Sources 对齐 | 可追溯 |
| 评测回归门禁（subset + recall/MRR 阈值） | hardening 锚点 |
| Router：条件边或删除无效状态 | 名实一致 |

### P1 — 效果提升

| 项 | Why |
|----|-----|
| 真实 Rerank + 接通 `ExperimentConfig.rerank` | Precision / 排序 |
| Query rewrite / multi-query | 难 query 召回 |
| Hybrid（BM25 + dense） | 专有名词 / 标识符 |
| Payload  enrichment + filter | 可运营缩小检索面 |
| `ResilientModelRouter` + token/cost 进 trace | 可运维 |

### P2 — 产品化

| 项 | Why |
|----|-----|
| 独立 indexing/ingest pipeline（非 页） | 已定方向 |
| 会话持久化 / 鉴权 | 多用户 |
| Code-aware chunk | 代码库问答 |
| 结构化日志与延迟看板 | 排障 |

### P3 — 高级

| 项 | Why |
|----|-----|
| HyDE / multi-hop agent | 长尾 |
| LLM-as-judge 默认进 CI | 贵但强信号 |
| GraphRAG 等 | 窄场景 |

---

## Appendix A — 能力地图总览

```mermaid
flowchart TB
  subgraph offline [Offline_Completed]
    KB[knowledge_base]
    CL[cleaner]
    CH[chunk_5_strategies]
    EM[embedding]
    QD[Qdrant]
    KB --> CL --> CH --> EM --> QD
  end

  subgraph online [Online]
    RT[create_rag_runner]
    R[router_Partial]
    QE[enhancer_Partial]
    RET[retrieval_Dense_Completed]
    RR[rerank_Passthrough]
    CX[context_Partial_unused_by_LLM]
    GEN[generation_Completed]
    VF[verification_Partial]
    RT --> R --> QE --> RET --> RR --> CX --> GEN --> VF
    QD --> RET
  end

  subgraph product [Product]
   [WS_Partial_stream]
    Eval[Eval_framework_Completed_CI_gate_Missing]
  end
  GEN -->
  RET --> Eval
  GEN --> Eval
```

## Appendix B — 关键证据路径

| 主题 | 路径 |
|------|------|
| DAG | `src/langgraph_rag/agent/workflow.py`, `nodes.py`, `state.py` |
| Runtime | `src/langgraph_rag/runtime/factory.py`, `rag_runner.py` |
| Retrieval strategies | `src/langgraph_rag/retrieval/strategies/` |
| Chunking | `src/langgraph_rag/chunking/`, `retrieval/chunkers/` |
| Trace I/O | `src/langgraph_rag/agent/tracing_wrap.py` |
| Experiments | `src/langgraph_rag/experiments/` |
| | `src/rag_app/` |
| Tests | `tests/unit/test_*pipeline*`, `test_chunking*`, `test_retrieval*`, `test_tracing*`, `test_experiment*`, `test_rag_app.py` |

---

*End of audit. No application source code was modified to produce this document.*
