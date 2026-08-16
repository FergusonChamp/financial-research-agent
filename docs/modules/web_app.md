# web_app — LangGraph RAG

独立应用层 `rag_app`：Web 知识助手应用层。**不修改** `agent_base` 与核心 RAG DAG。

## Product pages

| Path | Role |
|------|------|
| `/` | **Assistant** — chat；切换 chunk / retrieval / reranker |
| `/knowledge` | 上传 md/txt → 三策略 chunk → Qdrant |
| `/traces` | Trace Viewer（curated + raw spans） |
| `/evaluation` | 只读展示 matrix / stage 结果 |

应用名：**LangGraph RAG**

## Architecture

```text
Browser
  ├─ /              Assistant (WS chat + timeline + strategy controls)
  ├─ /knowledge     Upload → 3 chunk collections
  ├─ /traces        Curated + raw span viewer
  └─ /evaluation    Metrics UI
        │
        ▼
FastAPI (rag_app)
  ├─ GET  /api/status
  ├─ POST /api/session
  ├─ GET  /api/evaluation
  ├─ GET  /api/traces[/{id}]
  ├─ POST /api/knowledge/upload
  └─ WS   /ws/chat
        │
        ▼
create_rag_runner → Qdrant + optional BM25 corpus
  ├─ preferred: rag_exp_{recursive|semantic|parent_child}_…
  └─ fallback (recursive only): QDRANT_COLLECTION
```

## Startup

```bash
pip install -e ".[web,retrieval,workflow,dev]"
docker compose up -d qdrant
python scripts/prepare_indexes.py
python scripts/run_app.py
```

打开 [http://localhost:8000](http://localhost:8000)。

### Chunk strategy = switch collection

| Chunk strategy | Preferred collection | Fallback |
|----------------|----------------------|----------|
| `recursive` | `rag_exp_recursive_s800_o100` | env `QDRANT_COLLECTION` |
| `semantic` | `rag_exp_semantic_t0p8_lim800` | —（需预建或上传） |
| `parent_child` | `rag_exp_parent_child_p2000_c500` | —（需预建或上传） |

切分参数与 collection 名统一来自 `rag_app.chunk_params`（800/100、semantic 0.8、parent/child 2000/500）。

### Retrieval strategies

UI 可选：`dense` / `bm25` / `hybrid` / `multi_query` / `hyde`。  
`bm25` / `hybrid` 需要 `data/experiment_chunks/<collection>/` 语料（`prepare_indexes.py` 或 Knowledge 上传会写入）。

### Developer mode

页脚 **Developer mode** 或 `Ctrl+Shift+D`：temperature / context length / expand parent / timeline detail。

## 已实现

| 能力 | 说明 |
|------|------|
| 多轮对话 + WebSocket 节点流 | `/ws/chat`；时间线 + Sources |
| Chunk / Retrieval / Reranker | session + 每条消息覆盖 |
| Knowledge 上传 | 三策略入库 + BM25 语料目录 |
| Trace Viewer | `/traces` curated 分区 + raw timeline；首页 done 可跳转 |
| Evaluation 表 | Chunk / Retrieval / Rerank / Recall / MRR / Latency / Citation |
| Ready 门禁 | 未就绪禁用输入；banner 指引 prepare |

## 明确不做（当前边界）

| 缺口 | 说明 |
|------|------|
| Token 级 streaming | 仅节点级 `astream(updates)` |
| 页面内跑 benchmark | Evaluation 只读磁盘 |
| 持久会话 / 多用户鉴权 | 进程内内存 |
| metadata 过滤 UI | 策略存在，未开放过滤器控件 |

## How to run

1. `prepare_indexes.py` 后启动
2. `/` 切换 chunk / retrieval / reranker 提问；完成后点 trace 链接
3. `/knowledge` 上传补充文档
4. `/evaluation` 查看 matrix（先跑 `compare_rag_matrix.py`）

## Tests

```bash
pytest tests/unit/test_rag_app.py tests/unit/test_final_completion.py -q
```
