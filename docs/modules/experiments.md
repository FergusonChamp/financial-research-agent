# experiments — RAG 参数实验与基准框架

## 定位

RAG **参数实验**模块：在固定评测集上对比 chunk / retrieval / top_k 等配置。

**不修改** `agent_base`、Trace schema、既有 evaluation 框架、Retriever/Chunk schema、DAG。

## 优化闭环

```text
knowledge base
    ↓
generate evaluation dataset
    ↓
baseline (one-factor grid)
    ↓
change one variable
    ↓
run experiment
    ↓
compare metrics
    ↓
select configuration
```

## 模块

| 路径 | 职责 |
|------|------|
| `langgraph_rag.experiments.dataset_builder` | KB 审计、dataset 加载/校验 |
| `langgraph_rag.experiments.config` | `ExperimentConfig`、baseline 网格 |
| `langgraph_rag.experiments.metrics` | Recall/Precision/MRR/Hit、Keyword、Citation、Latency |
| `langgraph_rag.experiments.judge` | 可选 LLM Judge（`RAG_ENABLE_LLM_JUDGE`） |
| `langgraph_rag.experiments.index_prep` | 按配置切块并写入命名 Qdrant collection |
| `langgraph_rag.experiments.runner` | 跑评测并写 `experiments/results/` |
| `langgraph_rag.experiments.report` | 对比表与 `report.md` |

## Dataset

文件：[`data/evaluation/generated_rag_questions.json`](../../data/evaluation/generated_rag_questions.json)

- ≥50 题；`reference_answer` 摘自 `data/knowledge_base/langgraph/`
- difficulty：easy / medium / hard / negative
- category：concept / relationship / lookup / multi_doc / negative

重新生成（开发用）：

```bash
python scripts/_gen_eval_dataset.py
```

## Collection 命名

Chunk 轴使用独立 collection：

```text
rag_exp_{strategy}_s{size}_o{overlap}
```

- 已存在则跳过准备；`--force-reindex` 强制重建
- 冒烟 `experiments/configs/test.json`：`skip_prepare=true`，使用现网 `langgraph_rag_chunks`

## CLI

```bash
# 单次（默认 test.json，可 --limit 冒烟）
python scripts/run_rag_experiment.py \
  --dataset data/evaluation/generated_rag_questions.json \
  --config experiments/configs/test.json \
  --limit 3

# 写 baseline 配置并批量跑
python scripts/run_rag_experiment.py --write-baselines --baselines

# 对比
python scripts/compare_rag_experiments.py --results-dir experiments/results --write-report
```

## 指标

| 层 | 指标 |
|----|------|
| Retrieval | Recall@K, Precision@K, MRR, Hit Rate |
| Generation | Keyword Coverage（相对 reference）、Answer Length、Citation accuracy |
| Optional | LLM Judge 0–5（correctness/completeness/faithfulness） |

## 明确不做

RAGAS / DeepEval / 自动调参 / 改 DAG / 真 BM25·Hybrid·Rerank。
