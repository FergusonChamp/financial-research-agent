# Final RAG Capability Completion Audit & Plan

> 向最终能力补齐规划。实施顺序：STM 修复 → Phase B → Phase C → Phase D。

---

## 1. Current Capability Matrix

| Capability | Status | Evidence |
|---|---|---|
| Document cleaning | **Completed** | `retrieval/cleaner.py`, `scripts/process_documents.py` |
| Chunk: recursive / semantic / parent_child | **Completed** | `chunking/`, `chunking/selector.py` |
| Semantic chunk CLI `embed_fn` | **Partial** | `chunk_documents.py` 缺 embed；`experiments/index_prep.py` 完整 |
| Collection isolation (3× Qdrant) | **Completed** | `rag_app/config.py` `DEFAULT_CHUNK_COLLECTIONS` |
| Embedding + Qdrant index | **Completed** | `index_chunks.py`, `QdrantVectorStore` |
| / API **upload** entry | **Missing** | 无 Knowledge 页与 ingest 路由 |
| Router + conditional Direct Answer | **Completed** | `agent/workflow.py`, Phase A |
| Query normalize | **Partial** | `query/enhancer.py` 仅空白/标点 |
| LLM Query Rewrite | **Missing** | — |
| Query Decomposition | **Missing** | — |
| HyDE | **Missing** | — |
| Dense + metadata filter | **Completed** | `retrieval/strategies/dense.py` |
| BM25 (in-process) | **Completed** | `bm25.py` / `bm25_index.py` |
| BM25 index lifecycle vs upload/collection | **Partial** | Runner 启动加载；与 collection 不同步 |
| Hybrid RRF | **Completed** | `hybrid.py` `k=60` |
| Multi-query (rule) | **Partial** | 已实现；未暴露 |
| Rerank top50→top5 | **Completed** | `retrieve_candidate_k` + DashScope / Passthrough |
| Rerank before/after scores in trace | **Partial** | 仅 count |
| STM adapter + MEMORY items | **Completed** | `memory/conversation.py` |
| multi-turn STM 生效 | **Partial** | 每轮新建 runner |
| Vector LTM adapter | **Partial** | 默认 InMemory；save 不写 LTM |
| ContextAssembler 分节点 | **Partial** | generation/verification OK；STATE 无生产者 |
| Prompt registry + ModelRouter | **Completed** | generation / direct_answer |
| Token streaming | **Partial** | 仅节点级 astream |
| CitationVerifier (rule) | **Completed** | `verification/verifier.py` |
| Citation accuracy metric | **Completed** | `experiments/metrics.py` |
| Trace JSON + `/traces` UI | **Partial** | 缺 curated 字段 |
| Eval Recall@K / MRR / Latency | **Completed** | EvaluationRunner + experiments |
| Eval matrix chunk×retrieval×rerank | **Partial** | 组合不全 |
| Chat / Traces / Evaluation 页 | **Partial** | 无 Knowledge |
| Tracing infra (Phase 13) | **Completed** | TraceCollector |
| Evaluation framework (Phase 14) | **Completed** | agent_base.evaluation |

---

## 2. Remaining Gaps

### P0
1. STM 跨轮失效
2. LLM Query Rewrite
3. HyDE retrieval strategy
4. Evaluation 组合矩阵
5. 最小 Knowledge 入库入口
6. Trace 关键字段

### P1
7. Query Decomposition
8. BM25 语料与 collection 对齐
9. chunk_documents semantic embed_fn
10. Chat UI：hybrid/rerank/sources/verification
11. ContextAssembler STATE 注入
12. Evaluation 页 citation + 对比表

### P2
13. Token streaming
14. LTM 自动 write
15. Multi-query 暴露
16. Intent-based retrieval router
17. Trace curated panels

---

## 3. Recommended Implementation Order

```text
1. Fix STM wiring
2. Trace enrichment (scores+)
3. LLM Rewrite + HyDE
4. Eval matrix + report
5. Minimal Knowledge upload
6. Decomposition + BM25 sync
7. Chat/Eval UI polish
```

---

## 4. Final Architecture

```text
Upload → Clean → Chunk×3 → Embed → Qdrant×3

Query → Router → (Direct | LoadMemory → Rewrite → Decompose?
         → Dense|Hybrid|HyDE → Rerank → Assemble → Generate → Verify → SaveSTM)
```

---

## 5. Do Not Implement

- Multi-agent / 复杂 workflow engine
- 鉴权、分布式 serving
- SaaS tracing 主路径
- Elasticsearch
- RAGAS / DeepEval / 强制 LLM judge
- 重写 agent_base 协议

---

## 6. Phase Roadmap

### Phase B — Query Understanding + HyDE
Rewrite / Decomposition / HyDE；trace；`rewritten_queries` 通道。

### Phase C — + Observability
STM 跨轮；Knowledge upload；Trace/Chat polish；BM25 sync。

### Phase D — Evaluation matrix
chunk × retrieval × rerank → Recall@K / MRR / Latency / citation_accuracy。
