# rag_benchmark — RAG 参数评估

## 定位

Offline benchmark：对当前知识库回答「哪种 chunk / top_k / context 组合更好」。

不引入 RAGAS / DeepEval / LangSmith / 外部 SaaS。

## 数据流

```text
Knowledge Base
    ↓
Evaluation Dataset Generator（无 LLM，摘自 KB）
    ↓
Experiment Runner（curated configs）
    ↓
Different RAG Configurations（命名 Qdrant collection）
    ↓
Metrics（deterministic + 可选 Judge）
    ↓
Comparison Report（latest.json + report.md）
```

## 支持参数

| 轴 | 取值 |
|----|------|
| chunk_strategy | `recursive`, `semantic`, `parent_child`（benchmark）；`fixed`/`markdown` 仍可用但不进默认网格 |
| chunk_size / overlap | 500/800/1200，50/100/200（recursive） |
| semantic_threshold | 0.75 / 0.8 / 0.85 |
| parent_size / child_size | 1500–2000 / 400–600（config 可表达；默认 2000/500） |
| retrieval | Stage：dense；Matrix：`dense` / `hybrid` / `hyde`（见 `generate_matrix_configs`） |
| top_k | 3 / 5 / 8 / 10 |
| max_context_length | 2000 / 4000 / 8000 |
| temperature | 0 / 0.2 / 0.5 |
| max_tokens | 经 `ExperimentConfig.max_tokens` → runtime |
| expand_parent_context | parent_child 默认 true |

## Metrics

| 指标 | 含义 |
|------|------|
| Recall@K | top-K 是否命中 expected_sources |
| Precision@K | top-K 中正确 source 比例 |
| MRR | 首个相关结果秩倒数 |
| Keyword Coverage | answer 覆盖 expected_keywords |
| Answer length | 辅助异常检测 |
| Citation accuracy | answer 中路径是否来自 retrieved（无 citation → N/A） |
| Latency | Trace spans 时长之和 |
| LLM Judge（可选） | correctness / completeness / groundedness（`RAG_ENABLE_LLM_JUDGE`） |

## CLI

```bash
python scripts/run_rag_benchmark.py --write-configs
python scripts/run_rag_benchmark.py --limit 2
python scripts/run_rag_benchmark.py
# chunk × retrieval × rerank 矩阵（与 Stage 共用 canonical 题集）
python scripts/compare_rag_matrix.py --limit 3 --no-prepare
```

输出：

- `experiments/results/experiment_*.json`
- `experiments/results/latest.json`
- `experiments/results/report.md`
- Matrix：`evaluation/results/rag_matrix_latest.json`

## 如何新增 strategy

1. 实现 `ChunkingStrategy.chunk()` 于 `langgraph_rag/chunking/`
2. 注册到 `STRATEGY_NAMES` + `CHUNKER_REGISTRY`
3. 在 `generate_benchmark_configs()` 增加 curated 点
4. 补单元测试（mock，无网络）

## Dataset

[`data/evaluation/rag_benchmark_questions.json`](../../data/evaluation/rag_benchmark_questions.json)

字段：`id`, `question`, `type`, `expected_sources`, `expected_keywords`, `reference_answer`。
