# evaluation — 模块边界

## 两套 API

### A. ExactMatch 冒烟（原有）

| 类型 | 角色 |
|------|------|
| `EvaluationCase` / `EvalCase` | `input` / `expected` 用例（`base.py`） |
| `Dataset` | 用例集合 |
| `EvalResult` | 单条结果 |
| `EvaluationReport` | 通过率报告 |
| `EvalRunner` | 批跑 + Scorer |
| `ExactMatchScorer` | 精确匹配打分 |

### B. Trace 指标评测（Phase 14）

| 类型 | 角色 |
|------|------|
| `dataset.EvaluationCase`（导出别名 `TraceEvaluationCase`） | `question` / `expected_sources` / `expected_keywords` |
| `EvaluationDataset` + `load_dataset` | JSON 数据集 |
| `EvaluationRunner` | 调用 TraceableRunner，读 `last_trace` |
| `MetricEvaluationReport` | Recall@K / MRR / keyword / latency |
| `evaluate_trace` 等 | 确定性指标，不调 LLM |

数据来自 Phase 13 `TraceRecord`：

- retrieval span → `retrieved_chunks[{chunk_id,score,source_path}]`
- generation span → `answer`
- latency → span `duration_ms` 之和

```bash
python scripts/evaluate_rag.py
# → evaluation/results/latest.json
```

导入 Trace 用例：

```python
from agent_base.evaluation.dataset import EvaluationCase, load_dataset
```

## C. Experiments / Matrix（业务仓）

| 类型 | 角色 |
|------|------|
| `ExperimentConfig` / `generate_matrix_configs` | chunk × retrieval × rerank 网格 |
| `run_experiment` | 索引准备 → RAGRunner → metrics |
| `scripts/compare_rag_matrix.py` | 写出 `evaluation/results/rag_matrix_latest.json` |
| `rag_app.evaluation_service` | Evaluation 页聚合；**优先 matrix**，缺失时标明 stage 而非伪装矩阵 |

Canonical 题集：`data/evaluation/rag_benchmark_questions.json`（Stage 与 Matrix 共用）。

```bash
python scripts/compare_rag_matrix.py --limit 3 --no-prepare
# → evaluation/results/rag_matrix_latest.json
# /evaluation 展示 Chunk | Retrieval | Rerank | Recall | MRR | Latency | Citation
```

## 明确不做

- RAGAS / DeepEval（可选 LLM Judge 仅实验开关）
- 自建评测 SaaS / CI gate（本阶段）
- 替代 Langfuse / LangSmith UI
- Evaluation 页内触发长时间 benchmark
