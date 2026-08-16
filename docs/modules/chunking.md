# Chunking Strategy Framework

业务侧切块策略位于 `langgraph_rag.chunking`，统一输出 `Chunk` schema，供离线索引与后续 evaluation 对比。

```text
CleanDocument
    → create_chunker(strategy)
        → Recursive / Fixed / Markdown / Semantic(placeholder)
    → list[Chunk] → data/chunks/*.json
```

## Strategies

| Strategy | 适用 | 说明 |
|----------|------|------|
| **recursive** | 通用默认 | 包装既有 RecursiveChunker（节内递归切分 + overlap） |
| **fixed** | 简单长文 | 固定窗口 `chunk_size` / `overlap` |
| **markdown** | 知识库 MD | 按 `#`/`##`/`###` 切分；`metadata.header_path` |
| **semantic** | 未来 | 接口占位；embedding 边界检测尚未实现 |

## CLI

```bash
python scripts/chunk_documents.py --strategy recursive
python scripts/chunk_documents.py --strategy fixed --output-dir data/chunks_fixed
python scripts/chunk_documents.py --strategy markdown --output-dir data/chunks_md
```

`--chunker` 与 `--strategy` 同义；同时指定时以 `--strategy` 为准。

## 约束

- 不改变 Chunk JSON 字段协议（`index_chunks.py` 可继续消费）。
- 换策略后需重新 embedding / Qdrant（向量空间与 chunk 边界均变化）。
