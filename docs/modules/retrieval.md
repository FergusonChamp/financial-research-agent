# retrieval — 模块边界

## 提供

| 类型 | 角色 |
|------|------|
| `Retriever` / `DocumentHit` | 检索协议；`from_chunk` |
| `Document` / `Chunk` / `Embedding` / `Metadata` | RAG 数据契约 |
| `NoOpRetriever` / `VectorRetriever` | NoOp（历史桩，请改用 Qdrant） |
| `QdrantVectorRetriever` | 可实例化 Qdrant 后端（`[retrieval]`）；仅 `aretrieve` |
| Retrieval strategies | `langgraph_rag.retrieval.strategies`（见下表） |

**不做**：解析、切块流水线、索引 upsert 管线（由业务仓负责写入 collection）。

## Retrieval strategies

| 名称（`RAG_RETRIEVAL_STRATEGY`） | 类 | 状态 |
|------|------|------|
| `dense`（默认） | `DenseVectorRetrievalStrategy` | 实现：包装 `VectorRetriever` |
| `bm25` | — | **factory fail-fast**（`ValueError`，尚未实现） |
| `hybrid` | — | **factory fail-fast**（`ValueError`，尚未实现） |
| `metadata` / `metadata_filter` | `MetadataFilterRetrievalStrategy` | v1：保存 `filters`，透传内层 dense |

工厂：`create_retrieval_strategy(name, *, retriever=..., filters=...)`。  
兼容导入：`langgraph_rag.retrieval.strategy` 仍 re-export dense / ABC。

Trace：retrieval span 的 `metadata.strategy` 写入策略 `name`。

## Daily RAG collection

| Collection | 用途 |
|------------|------|
| `langgraph_rag_chunks`（默认） | 日常 `run_rag.py` |
| `rag_exp_*` | benchmark / Stage 实验 |

示例：将日常问答指到实验优胜库：

```bash
export QDRANT_COLLECTION=rag_exp_recursive_s800_o100
python scripts/run_rag.py "What is LangGraph?"
```

Docker Qdrant 使用 `qdrant/qdrant:v1.18.2`（与 `qdrant-client` 1.18 对齐）。升级镜像后执行 `docker compose up -d qdrant`；volume 异常时可删 `qdrant_data` 再重建索引。

### Future

- BM25 / Elasticsearch / OpenSearch 关键词检索
- Hybrid fusion（RRF / 加权）
- MetadataFilter 真实 Qdrant payload filter
- Multi-query 扩展检索

## 用法

```python
from langgraph_rag.retrieval.strategies import create_retrieval_strategy

strategy = create_retrieval_strategy("dense", retriever=vector_retriever)
hits = await strategy.retrieve(["问题"], top_k=5)
```

```python
async def embed_fn(q: str) -> list[float]:
    result = await router.aembed("embed.default", [q])
    return result.vectors[0]

retriever = QdrantVectorRetriever(collection="docs", url="http://localhost:6333", embed_fn=embed_fn)
hits = await retriever.aretrieve("问题", ctx, top_k=5)
```
