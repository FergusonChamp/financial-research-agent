# Final RAG Capability Audit（P0/P1 修复后）

审计日期：2026-07-31（修复轮次后更新）  
范围：`src/langgraph_rag/`、`src/rag_app/`、`scripts/`、`tests/unit/`、`docs/`

---

## Verdict

| 维度 | 结论 |
|------|------|
| **Final RAG 能力** | **Ready** |
| 可主链路 | Router → Memory → Rewrite/Decompose → dense/BM25/hybrid/multi_query/HyDE → Rerank → Context → Generation → Verification → Trace/Eval |
| 本轮已修 P0/P1 | 切分参数一致性、BM25 空语料诊断、multi_query UI、chat 双跑、curated Trace UI、Evaluation matrix 优先与提示、文档对齐 |
| 明确不宣称 | Token streaming、Redis 会话、verification 重生成、鉴权、页面内跑评测 |

---

## Capability Matrix

| Capability | Status | Evidence |
|------------|--------|----------|
| 三策略 chunk + 统一参数 | Completed | `rag_app/chunk_params.py`；`knowledge_service` / `prepare_indexes` 共用 |
| Upload → Qdrant + experiment_chunks | Completed | `knowledge_service.ingest_upload` |
| dense/bm25/hybrid/multi_query/hyde | Completed | factory + UI；BM25 空语料 `ValueError` |
| Router + Direct/RAG + Memory | Completed | `workflow.py` router→load_memory→分支 |
| STM/LTM write | Completed | `create_save_memory_node` |
| ContextSelector/Assembler | Completed | `context/` |
| Curated Trace API + UI | Completed | `trace_curated.py`；`traces.js` 分区；首页链接 |
| Evaluation matrix 优先 | Completed | `evaluation_service` kind=matrix/stage + hint |
| Token streaming | Missing（P2） | 节点级 only |
| Verify regenerate loop | Missing（P2） | observability only |

---

## 已修复缺陷（本轮）

1. **Upload 用默认 ChunkerConfig(500)** → 现用 800/100 等参数  
2. **BM25/Hybrid 空目录静默空检索** → 明确报错 + status `bm25_corpus`  
3. **multi_query 未进 UI** → Assistant 可选  
4. **chat astream 后再 ainvoke 双跑** → 移除；缺 answer 直接 error  
5. **伪近零 duration** → 墙钟间隔；精确耗时看 Trace  
6. **Trace UI 仅 JSON dump** → curated 分区面板  
7. **Eval 页把 Stage dense 伪装成矩阵** → kind + hint  
8. **Matrix 默认题集不一致** → 改用 `rag_benchmark_questions.json`  
9. **文档过时（dense-only / 无 Trace / 无 upload）** → 已更新  

---

## 剩余 P2（不实现）

- Token 级 streaming、Redis/checkpointer、LLM Router、verification 失败重试、OTLP、鉴权、CI gate

---

## 验收

```bash
pytest tests/unit -q
python scripts/prepare_indexes.py   # 需 Qdrant + API Key
python scripts/run_app.py
# 验证：三 chunk 可选、bm25/hybrid/multi_query、Trace 链接与 curated、Eval hint/matrix
```
