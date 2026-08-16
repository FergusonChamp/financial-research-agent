# Final RAG Capability

本项目是面向 AI Agent / RAG Engineer 的完整 RAG。业务图直接使用 LangGraph，复用 `agent_base` 提供的模型路由、记忆协议、上下文、追踪和评估能力。

## Knowledge ingestion

```text
TXT / Markdown upload or prepare_indexes
  → document cleaning
  → recursive / semantic / parent-child chunking（统一参数：800/100、t=0.8、p2000/c500）
  → embedding
  → Qdrant collections + data/experiment_chunks/<collection>
```

切分参数与 collection 命名共用 `rag_app.chunk_params`，避免上传默认 ChunkerConfig(500) 与预建库不一致。

## Question answering DAG

```text
START → Router → Load Memory
                    ├─ Direct Answer → Save Memory → END
                    └─ Query Rewrite → optional Decomposition
                         → dense / BM25 / hybrid / multi_query / HyDE
                         → passthrough / DashScope Reranker
                         → ContextSelector + ContextAssembler
                         → LLM Generation
                         → Citation Verification
                         → Save Memory → END
```

## Memory

- STM：按 session 保存 turns，Direct/RAG 路径均先 `load_memory`
- LTM：默认 `InMemoryLongTermMemory`；`RAG_VECTOR_LTM=true` 时写 Qdrant。每轮保存用户原话（无 LLM）

## Observability

- Trace 落盘 + `/api/traces/{id}` 返回 `{ raw, curated }`
- Trace Viewer 优先展示 curated 分区；首页 done 可跳转 `/traces?id=…`
- 精确节点耗时以 Trace span 为准

## Evaluation

- Canonical 题集：`data/evaluation/rag_benchmark_questions.json`
- Matrix：`python scripts/compare_rag_matrix.py`
- 结果：`evaluation/results/rag_matrix_latest.json`
- Evaluation 页优先展示 matrix；若仅有 Stage dense 结果会明确提示，不伪装为矩阵

## Verification

```bash
pytest tests/unit -q
docker compose up -d qdrant
python scripts/prepare_indexes.py
python scripts/run_app.py
```
