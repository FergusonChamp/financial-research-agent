# RAG Final Capability Plan

向高级 RAG 系统：功能完整、有高级技术点、架构清晰。  
**不是**托管生产系统；禁止过度工程与重写 Shared Kernel。

---

## Capability Matrix（摘要）

| Area | Status |
|------|--------|
| Cleaning / 三策略 Chunk / Embedding / Qdrant | Completed |
| Dense / Metadata filter / Multi-query / Rerank | Completed |
| **BM25 / Hybrid (RRF)** | **Completed（Phase A）** |
| Router 条件边 + Direct Answer | **Completed（Phase A）** |
| Memory STM + Vector LTM adapter | **Completed（Phase A）** |
| ContextAssembler 分节点注入 | **Completed（Phase A）** |
| Trace Viewer API + 页面 | **Completed（Phase A）** |
| HyDE / LLM rewrite / Decomposition | Missing → Phase B |
| Upload 入库 UI | Missing → Phase C+ |
| chunk × retrieval 评测网格 | Partial → Phase D |

---

## Phase A（已实现）范围

只做：

1. **A1** Router conditional pipeline  
2. **A2** Memory adapters + ContextAssembler  
3. **A3** BM25 + Hybrid（RRF）  
4. **A4** 最小 Trace Viewer  

不做：HyDE、LLM rewrite、decomposition、复杂上传。

### Phase A DAG

```text
START → router
          ├─ need_rag=False → direct_answer → save_memory → END
          └─ need_rag=True  → load_memory → query_enhancer
                             → retrieval → rerank → context
                             → generation → verification → save_memory → END
```

### Memory 数据流

```text
metadata.session_id
  → ConversationMemoryAdapter (ShortTermMemory) 读写 turns
  → VectorLongTermMemory | InMemoryLongTermMemory 检索
  → ContextItem(type=MEMORY) 合并进 context_items
```

默认 LTM 为进程内；`RAG_VECTOR_LTM=true` 时接 Qdrant `RAG_MEMORY_COLLECTION`。

### Hybrid 流程

```text
Dense.retrieve + BM25.retrieve(chunk JSON 语料)
  → Reciprocal Rank Fusion (k=60)
  → VectorSearchResult[]
```

### Trace Viewer

- `GET /api/traces` / `GET /api/traces/{id}`
- 页面 `/traces`：列表 · timeline · span detail · metadata  
- 数据源：`logs/traces/trace_*.json`

---

## 后续 Phase（未开始）

- **B**：LLM rewrite、decomposition、HyDE  
- **C**：上传入库体验增强  
- **D**：chunk × retrieval × rerank 评测报告网格  

---

## 约束

- 复用 VectorRetriever / EmbeddingIndexer / TraceCollector / EvaluationRunner / ContextBuilder / ModelRouter / Reranker / agent_base.memory  
- 不修改 agent_base 核心协议、Evaluation framework、Retriever schema  
- 业务能力仅在 `langgraph_rag` / `rag_app`
