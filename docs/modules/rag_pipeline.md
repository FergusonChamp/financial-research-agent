# RAG Pipeline（业务 DAG）

`langgraph_rag` 线性 LangGraph：

```text
START
  → router          (规则：greeting/空查询 → need_rag=False；默认 True)
  → query_enhancer  (规范化；接口返回 list[str])
  → retrieval       (DenseVectorRetrievalStrategy → VectorRetriever)
  → rerank          (PassthroughReranker；重算 context_items)
  → context         (ContextBuilder)
  → generation      (LLMNode + PromptInjector)
  → verification    (空答案 / 无 context → verified=False)
  → END
```

本阶段**无 conditional edge**：`need_rag=False` 仍走全链路，仅写入 `route_reason` 与 trace。

## 模块位置

| 能力 | 路径 |
|------|------|
| Router | `langgraph_rag.routing.RAGRouter` |
| Query enhance | `langgraph_rag.query.QueryEnhancer` |
| Retrieval strategy | `langgraph_rag.retrieval.strategies`（默认 dense；兼容 `retrieval.strategy`） |
| Rerank | `langgraph_rag.reranking` |
| Verify | `langgraph_rag.verification.AnswerVerifier` |

## Future extension points

- LLM / 小模型 Router
- HyDE / multi-query LLM rewrite
- BM25 / Hybrid / MultiQuery strategy
- Cross-encoder / DashScope rerank
- Citation LLM-as-judge verification
- 基于 `need_rag` 的 conditional edge（跳过检索）
